"""Realistic A-share micro-cap T+1 execution and daily mark-to-market backtest engine.

Hard invariants enforced on every trading day:
1. Signal generated at T close -> executed at T+1 adj_vwap (or adj_open).
2. Unadjusted exact limit-up / limit-down detection + trade_status == '停牌' lock.
3. Strict cash conservation: unsellable holdings lock capital; buy orders are scaled
   down / truncated so cash >= 0 on every day (zero implicit leverage).
4. Passive ST / risk-filter / delisting carry: dropped holdings are never magically
   liquidated at prior close; they stay held until their first tradable sell day
   and absorb 100% of realized losses.
5. Supports fixed bps tiers and liquidity-linked square-root impact at explicit AUM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, ProjectConfig

WeightBuilderFn = Callable[[pd.Timestamp, Dict[str, float]], Tuple[Dict[str, float], List[str]]]


@dataclass
class ExecutionSpec:
    exec_price_col: str = "adj_vwap"  # "adj_vwap" or "adj_open"
    lock_mode: str = "one_tick"       # "one_tick" (一字板) | "close_limit" (收盘封板严苛)
    buy_blocked_mode: str = "rollover"  # "cash" | "rollover"
    cost_mode: str = "fixed"          # "fixed" | "sqrt_impact"
    buy_bps: float = 10.0
    sell_bps: float = 15.0
    aum: float = 30_000_000.0
    sqrt_c0_buy_bps: float = 3.0
    sqrt_c0_sell_bps: float = 8.0
    sqrt_c1: float = 0.25


@dataclass
class BacktestResult:
    daily: pd.DataFrame               # index=date: nav, ret, cash_weight, turnover, cost_drag, n_holdings, fill_rate
    holdings_history: Dict[pd.Timestamp, Dict[str, float]] = field(default_factory=dict)
    total_buy_attempts: int = 0
    total_buy_blocked: int = 0
    total_sell_attempts: int = 0
    total_sell_blocked: int = 0


def _build_market_lookup(daily_df: pd.DataFrame) -> Dict[pd.Timestamp, Dict[str, Dict[str, float]]]:
    """Index daily market fields by date -> code -> dict for fast O(1) day-by-day execution."""
    needed = [
        "date", "code", "open", "high", "low", "close",
        "adj_open", "adj_close", "adj_vwap",
        "limit_up", "limit_down", "trade_status", "adv_20", "vol_20_daily",
    ]
    cols = [c for c in needed if c in daily_df.columns]
    df = daily_df[cols].copy()

    lookup: Dict[pd.Timestamp, Dict[str, Dict[str, float]]] = {}
    for dt, grp in df.groupby("date", sort=True):
        codes = grp["code"].to_numpy()
        opens = grp["open"].to_numpy(dtype=np.float64)
        highs = grp["high"].to_numpy(dtype=np.float64)
        lows = grp["low"].to_numpy(dtype=np.float64)
        closes = grp["close"].to_numpy(dtype=np.float64)
        a_open = grp["adj_open"].to_numpy(dtype=np.float64)
        a_close = grp["adj_close"].to_numpy(dtype=np.float64)
        a_vwap = grp["adj_vwap"].to_numpy(dtype=np.float64)
        lim_up = grp["limit_up"].to_numpy(dtype=np.float64)
        lim_dn = grp["limit_down"].to_numpy(dtype=np.float64)
        status = grp["trade_status"].to_numpy()
        adv20 = grp["adv_20"].to_numpy(dtype=np.float64) if "adv_20" in grp.columns else np.full(len(grp), np.nan)
        vol20 = grp["vol_20_daily"].to_numpy(dtype=np.float64) if "vol_20_daily" in grp.columns else np.full(len(grp), 0.03)

        day_map: Dict[str, Dict[str, float]] = {}
        for i in range(len(codes)):
            day_map[str(codes[i])] = {
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
                "adj_open": float(a_open[i]),
                "adj_close": float(a_close[i]),
                "adj_vwap": float(a_vwap[i]),
                "limit_up": float(lim_up[i]),
                "limit_down": float(lim_dn[i]),
                "suspended": (str(status[i]) == "停牌"),
                "adv_20": float(adv20[i]) if np.isfinite(adv20[i]) and adv20[i] > 0 else 1e7,
                "vol_20": float(vol20[i]) if np.isfinite(vol20[i]) and vol20[i] > 0 else 0.03,
            }
        lookup[pd.Timestamp(dt)] = day_map
    return lookup


def _is_buy_blocked(bar: Optional[Dict[str, float]], lock_mode: str) -> bool:
    """Return True if stock cannot be bought on execution day T+1."""
    if bar is None or bar["suspended"]:
        return True
    lu = bar["limit_up"]
    if not np.isfinite(lu) or lu <= 0:
        return False
    # One-tick locked limit-up board: open >= limit_up and low >= limit_up
    one_tick_up = (bar["open"] >= lu * 0.999) and (bar["low"] >= lu * 0.999)
    if lock_mode == "one_tick":
        return bool(one_tick_up)
    # Strict close_limit control: also blocks open-at-limit or close-at-limit
    return bool(one_tick_up or (bar["open"] >= lu * 0.999) or (bar["close"] >= lu * 0.999))


def _is_sell_blocked(bar: Optional[Dict[str, float]], lock_mode: str) -> bool:
    """Return True if stock cannot be sold on execution day T+1."""
    if bar is None or bar["suspended"]:
        return True
    ld = bar["limit_down"]
    if not np.isfinite(ld) or ld <= 0:
        return False
    one_tick_dn = (bar["open"] <= ld * 1.001) and (bar["high"] <= ld * 1.001)
    if lock_mode == "one_tick":
        return bool(one_tick_dn)
    return bool(one_tick_dn or (bar["open"] <= ld * 1.001) or (bar["close"] <= ld * 1.001))


def _compute_trade_cost_rate(
    side: str,
    trade_notional: float,
    bar: Dict[str, float],
    spec: ExecutionSpec,
) -> float:
    """Return one-way proportional cost rate (decimal, e.g. 0.0010 = 10 bps)."""
    if spec.cost_mode == "fixed":
        bps = spec.buy_bps if side == "buy" else spec.sell_bps
        return bps * 1e-4
    # Square-root market impact model: c0_bps + c1 * sigma_20d * sqrt(trade_val / adv_20)
    c0 = (spec.sqrt_c0_buy_bps if side == "buy" else spec.sqrt_c0_sell_bps) * 1e-4
    adv = max(bar["adv_20"], 1e6)
    sigma = min(max(bar["vol_20"], 0.005), 0.15)
    part = max(trade_notional, 0.0) / adv
    impact = spec.sqrt_c1 * sigma * np.sqrt(part)
    # Cap extreme single-trade impact at 5% to remain realistic
    return float(min(c0 + impact, 0.05))


def _get_exec_price(bar: Dict[str, float], col: str) -> float:
    px = bar.get(col, np.nan)
    if np.isfinite(px) and px > 0:
        return float(px)
    for fallback in ("adj_open", "adj_close"):
        fpx = bar.get(fallback, np.nan)
        if np.isfinite(fpx) and fpx > 0:
            return float(fpx)
    return np.nan


def run_backtest(
    daily_df: pd.DataFrame,
    rebalance_dates: Sequence[pd.Timestamp],
    weight_builder: WeightBuilderFn,
    start_date: str,
    end_date: str,
    spec: Optional[ExecutionSpec] = None,
    market_lookup: Optional[Dict[pd.Timestamp, Dict[str, Dict[str, float]]]] = None,
) -> BacktestResult:
    """Execute daily mark-to-market backtest over [start_date, end_date].

    Timeline discipline:
    - On rebalance signal date T, call weight_builder(T, current_weights_at_T_close) -> (target_w, backups).
    - Pending orders execute on the next trading day T+1 at exec_price (adj_vwap or adj_open).
    - Unexecuted sell orders (suspended/limit-down) stay pending and retry every trading day until sold.
    - Daily portfolio NAV is marked at close using adj_close (carrying last known adj_close if suspended).
    """
    spec = spec or ExecutionSpec()
    lookup = market_lookup if market_lookup is not None else _build_market_lookup(daily_df)

    all_dates = sorted(
        dt for dt in lookup.keys()
        if pd.Timestamp(start_date) <= dt <= pd.Timestamp(end_date)
    )
    if len(all_dates) < 2:
        raise ValueError("Insufficient trading dates in backtest range.")

    rebal_set = {pd.Timestamp(d) for d in rebalance_dates}

    # Portfolio state in monetary RMB terms scaled to spec.aum
    cash: float = float(spec.aum)
    shares: Dict[str, float] = {}          # code -> adjusted share units (notional = shares * adj_close)
    last_close: Dict[str, float] = {}      # code -> last observed valid adj_close

    pending_target: Optional[Dict[str, float]] = None
    pending_backups: List[str] = []
    forced_exits: set = set()              # codes scheduled to sell that were blocked earlier

    records: List[Dict[str, float]] = []
    holdings_hist: Dict[pd.Timestamp, Dict[str, float]] = {}

    buy_attempts = 0
    buy_blocked = 0
    sell_attempts = 0
    sell_blocked = 0
    prev_nav = float(spec.aum)

    for dt in all_dates:
        day_map = lookup[dt]

        # Update last known adj_close for any currently held stock trading today
        for c in list(shares.keys()):
            bar = day_map.get(c)
            if bar is not None and np.isfinite(bar["adj_close"]) and bar["adj_close"] > 0:
                last_close[c] = bar["adj_close"]

        turnover_today = 0.0
        cost_today = 0.0
        day_buy_att = 0
        day_buy_blk = 0

        # Execute pending rebalance OR retry previously blocked forced exits
        has_work = (pending_target is not None) or bool(forced_exits)
        if has_work:
            # Mark pre-trade equity using execution price where tradable, else last_close
            pre_val = cash
            for c, sh in shares.items():
                bar = day_map.get(c)
                px = _get_exec_price(bar, spec.exec_price_col) if bar is not None else np.nan
                if not np.isfinite(px) or px <= 0:
                    px = last_close.get(c, 0.0)
                pre_val += sh * px

            target_w = pending_target if pending_target is not None else {}
            if pending_target is not None:
                # Any currently held stock absent from new target_w becomes a forced exit
                for c in list(shares.keys()):
                    if target_w.get(c, 0.0) <= 1e-10:
                        forced_exits.add(c)
                # Stocks present in target_w are no longer forced exits
                for c, w in target_w.items():
                    if w > 1e-10 and c in forced_exits:
                        forced_exits.discard(c)

            # STEP 1: Execute ALL sells first (full exits + partial trims)
            sell_codes = list(shares.keys())
            for c in sell_codes:
                sh = shares.get(c, 0.0)
                if sh <= 1e-12:
                    shares.pop(c, None)
                    forced_exits.discard(c)
                    continue
                bar = day_map.get(c)
                px = _get_exec_price(bar, spec.exec_price_col) if bar is not None else np.nan
                cur_val = sh * (px if np.isfinite(px) and px > 0 else last_close.get(c, 0.0))

                if pending_target is not None:
                    tgt_val = pre_val * target_w.get(c, 0.0)
                elif c in forced_exits:
                    tgt_val = 0.0
                else:
                    continue

                sell_val = cur_val - tgt_val
                if sell_val <= 1e-6:
                    continue

                sell_attempts += 1
                if _is_sell_blocked(bar, spec.lock_mode) or not np.isfinite(px) or px <= 0:
                    sell_blocked += 1
                    if tgt_val <= 1e-6:
                        forced_exits.add(c)
                    continue

                # Execute sell
                sell_sh = sh if tgt_val <= 1e-6 else min(sh, sell_val / px)
                gross_proceeds = sell_sh * px
                c_rate = _compute_trade_cost_rate("sell", gross_proceeds, bar, spec)
                c_amt = gross_proceeds * c_rate
                cash += (gross_proceeds - c_amt)
                cost_today += c_amt
                turnover_today += gross_proceeds / max(pre_val, 1e-8)

                rem_sh = sh - sell_sh
                if rem_sh <= 1e-10 or tgt_val <= 1e-6:
                    shares.pop(c, None)
                    forced_exits.discard(c)
                else:
                    shares[c] = rem_sh

            # STEP 2: Execute buys strictly within available cash (ZERO implicit leverage)
            if pending_target is not None and cash > 1.0:
                desired_buys: List[Tuple[str, float]] = []
                blocked_budget = 0.0

                for c, tw in target_w.items():
                    if tw <= 1e-10:
                        continue
                    bar = day_map.get(c)
                    px = _get_exec_price(bar, spec.exec_price_col) if bar is not None else np.nan
                    cur_sh = shares.get(c, 0.0)
                    cur_val = cur_sh * (px if np.isfinite(px) and px > 0 else last_close.get(c, 0.0))
                    tgt_val = pre_val * tw
                    need = tgt_val - cur_val
                    if need <= 1e-6:
                        continue

                    buy_attempts += 1
                    day_buy_att += 1
                    if _is_buy_blocked(bar, spec.lock_mode) or not np.isfinite(px) or px <= 0:
                        buy_blocked += 1
                        day_buy_blk += 1
                        blocked_budget += need
                        continue
                    desired_buys.append((c, need))

                # Optional rollover into ranked backup queue (N+1, N+2, ...)
                if spec.buy_blocked_mode == "rollover" and blocked_budget > 1.0 and pending_backups:
                    avg_slot = pre_val / max(len(target_w), 1)
                    rem_b = blocked_budget
                    for bc in pending_backups:
                        if rem_b <= 1.0:
                            break
                        if bc in shares and shares[bc] > 1e-10:
                            continue
                        bbar = day_map.get(bc)
                        bpx = _get_exec_price(bbar, spec.exec_price_col) if bbar is not None else np.nan
                        if _is_buy_blocked(bbar, spec.lock_mode) or not np.isfinite(bpx) or bpx <= 0:
                            continue
                        alloc = min(rem_b, avg_slot)
                        desired_buys.append((bc, alloc))
                        rem_b -= alloc

                # Scale down desired buys if unsellable locked positions leave cash < sum(desired)
                tot_desired = sum(v for _, v in desired_buys)
                if tot_desired > 1e-6:
                    # Leave tiny buffer for transaction cost so cash strictly >= 0
                    scale = min(1.0, (cash * 0.9999) / tot_desired)
                    for c, raw_need in desired_buys:
                        bar = day_map.get(c)
                        px = _get_exec_price(bar, spec.exec_price_col)
                        gross_budget = raw_need * scale
                        c_rate = _compute_trade_cost_rate("buy", gross_budget, bar, spec)
                        # gross_trade * (1 + c_rate) <= cash
                        max_gross = min(gross_budget / (1.0 + c_rate), cash / (1.0 + c_rate))
                        if max_gross <= 1e-6:
                            continue
                        c_amt = max_gross * c_rate
                        total_out = max_gross + c_amt
                        if total_out > cash:
                            max_gross = cash / (1.0 + c_rate)
                            c_amt = cash - max_gross
                            total_out = cash
                        cash -= total_out
                        shares[c] = shares.get(c, 0.0) + (max_gross / px)
                        last_close[c] = bar["adj_close"] if (np.isfinite(bar["adj_close"]) and bar["adj_close"] > 0) else px
                        cost_today += c_amt
                        turnover_today += max_gross / max(pre_val, 1e-8)

            # Clear pending rebalance after execution day
            pending_target = None
            pending_backups = []

        # End-of-day mark-to-market valuation at adj_close
        eq_val = 0.0
        cur_weights: Dict[str, float] = {}
        for c, sh in shares.items():
            bar = day_map.get(c)
            px = bar["adj_close"] if (bar is not None and np.isfinite(bar["adj_close"]) and bar["adj_close"] > 0) else last_close.get(c, 0.0)
            v = sh * px
            eq_val += v
            cur_weights[c] = v

        nav = cash + eq_val
        if nav > 1e-8:
            cur_weights = {c: v / nav for c, v in cur_weights.items() if v > 1e-8}
        else:
            cur_weights = {}

        # Strict cash conservation check (allow tiny floating epsilon -1e-6)
        if cash < -1e-4:
            raise AssertionError(f"Cash conservation violated on {dt}: cash={cash:.6f}")
        cash = max(cash, 0.0)

        day_ret = (nav / prev_nav - 1.0) if prev_nav > 1e-8 else 0.0
        fill_rate = (1.0 - day_buy_blk / day_buy_att) if day_buy_att > 0 else 1.0
        records.append(
            {
                "date": dt,
                "nav": nav / float(spec.aum),
                "ret": day_ret,
                "cash_weight": cash / max(nav, 1e-8),
                "turnover": turnover_today,  # two-way = buys + sells divided by pre_val
                "cost_drag": cost_today / max(prev_nav, 1e-8),
                "n_holdings": len(cur_weights),
                "fill_rate": fill_rate,
            }
        )
        prev_nav = nav

        # At close of rebalance date T, compute signal for T+1 execution
        if dt in rebal_set:
            holdings_hist[dt] = dict(cur_weights)
            tgt, bkp = weight_builder(dt, cur_weights)
            pending_target = tgt
            pending_backups = bkp

    daily_res = pd.DataFrame(records).set_index("date")
    return BacktestResult(
        daily=daily_res,
        holdings_history=holdings_hist,
        total_buy_attempts=buy_attempts,
        total_buy_blocked=buy_blocked,
        total_sell_attempts=sell_attempts,
        total_sell_blocked=sell_blocked,
    )


def run_multibucket_backtest(
    daily_df: pd.DataFrame,
    all_trading_dates: Sequence[pd.Timestamp],
    horizon: int,
    weight_builder: WeightBuilderFn,
    start_date: str,
    end_date: str,
    spec: Optional[ExecutionSpec] = None,
    n_buckets: int = 5,
    market_lookup: Optional[Dict[pd.Timestamp, Dict[str, Dict[str, float]]]] = None,
) -> BacktestResult:
    """Average `n_buckets` staggered rebalance calendars to verify zero rebalance-day luck."""
    lookup = market_lookup if market_lookup is not None else _build_market_lookup(daily_df)
    dates = [pd.Timestamp(d) for d in all_trading_dates if pd.Timestamp(start_date) <= pd.Timestamp(d) <= pd.Timestamp(end_date)]
    eff_buckets = min(max(1, n_buckets), max(1, horizon))
    step = max(1, horizon // eff_buckets)
    offsets = [i * step for i in range(eff_buckets)]

    results = []
    for off in offsets:
        rebals = dates[off::horizon]
        res = run_backtest(
            daily_df=daily_df,
            rebalance_dates=rebals,
            weight_builder=weight_builder,
            start_date=start_date,
            end_date=end_date,
            spec=spec,
            market_lookup=lookup,
        )
        results.append(res)

    ret_mat = pd.concat([r.daily["ret"] for r in results], axis=1)
    avg_ret = ret_mat.mean(axis=1)
    avg_nav = (1.0 + avg_ret).cumprod()
    avg_df = pd.DataFrame(
        {
            "nav": avg_nav,
            "ret": avg_ret,
            "cash_weight": pd.concat([r.daily["cash_weight"] for r in results], axis=1).mean(axis=1),
            "turnover": pd.concat([r.daily["turnover"] for r in results], axis=1).mean(axis=1),
            "cost_drag": pd.concat([r.daily["cost_drag"] for r in results], axis=1).mean(axis=1),
            "n_holdings": pd.concat([r.daily["n_holdings"] for r in results], axis=1).mean(axis=1),
            "fill_rate": pd.concat([r.daily["fill_rate"] for r in results], axis=1).mean(axis=1),
        }
    )
    return BacktestResult(
        daily=avg_df,
        holdings_history=results[0].holdings_history,
        total_buy_attempts=sum(r.total_buy_attempts for r in results),
        total_buy_blocked=sum(r.total_buy_blocked for r in results),
        total_sell_attempts=sum(r.total_sell_attempts for r in results),
        total_sell_blocked=sum(r.total_sell_blocked for r in results),
    )
