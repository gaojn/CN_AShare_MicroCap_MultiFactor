"""Production post-close daily signal & rebalance trade-list generator.

Features:
- Automated Data Freshness Gate: hard-fails if daily bars or ANY selected factor
  have not updated to target date T or if micro-cap factor coverage < 90%.
- Stateful holdings input (`--holdings current_holdings.csv`) for exact 1.5x buffer
  retention and BUY / HOLD / SELL / BACKUP (N+1..N+20) order generation.
- Rounds suggested trade quantities down to exact A-share 100-share lots.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    CORE_ORTHOGONAL_FACTORS,
    DEFAULT_CONFIG,
    RESULTS_DIR,
    TAIL_EXCLUSION_FACTORS,
    ProjectConfig,
    ensure_dirs,
    get_factor_spec_map,
)
from src.data_loader import ClickHouseClient, fetch_latest_snapshot_for_live
from src.factor_selector import compute_composite_scores, preprocess_factors_cross_section
from src.portfolio_constructor import (
    build_l4_lightweight_lp,
    build_l4_score_tilt,
    build_l4_stratified_ew,
)
from src.universe_builder import (
    apply_hard_risk_filter,
    build_base_universe,
    compute_benchmark_industry_and_size,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("daily_micro_signal")


def _load_frozen_factors(pool_size: int) -> Tuple[List[str], Dict[str, int]]:
    """Load IS-frozen factor list & directions from results/, or fall back to pre-registered core."""
    meta_path = RESULTS_DIR / f"selected_factors_pool{pool_size}.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return list(meta["selected_factors"]), {k: int(v) for k, v in meta["directions"].items()}
    spec_map = get_factor_spec_map()
    factors = list(CORE_ORTHOGONAL_FACTORS)
    dirs = {f: spec_map[f].expected_dir for f in factors}
    return factors, dirs


def _load_current_holdings(holdings_path: Optional[Path]) -> Dict[str, float]:
    """Load current holdings CSV with columns `code` and (`weight` or `shares` or `market_value`)."""
    if holdings_path is None or not holdings_path.exists():
        return {}
    df = pd.read_csv(holdings_path)
    if df.empty or "code" not in df.columns:
        return {}
    df["code"] = df["code"].astype(str).str.strip()
    if "weight" in df.columns:
        w = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
    elif "market_value" in df.columns:
        mv = pd.to_numeric(df["market_value"], errors="coerce").fillna(0.0)
        w = mv / mv.sum() if mv.sum() > 0 else mv
    elif "shares" in df.columns and "price" in df.columns:
        mv = pd.to_numeric(df["shares"], errors="coerce").fillna(0.0) * pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
        w = mv / mv.sum() if mv.sum() > 0 else mv
    else:
        w = pd.Series(1.0 / len(df), index=df.index)
    return {c: float(wt) for c, wt in zip(df["code"], w) if wt > 1e-6}


def verify_freshness_gate(
    asof: pd.Timestamp,
    univ_today: pd.DataFrame,
    fac_long: pd.DataFrame,
    factors: List[str],
    min_cov: float = 0.90,
) -> Dict[str, float]:
    """Hard freshness & coverage gate — raises RuntimeError if live data is stale or incomplete."""
    if univ_today.empty:
        raise RuntimeError(f"FRESHNESS GATE FAILED: no daily bars found for {asof.date()}.")
    if fac_long.empty:
        raise RuntimeError(f"FRESHNESS GATE FAILED: zero factor rows in the_quant for {asof.date()}.")

    u_codes = set(univ_today["code"].unique())
    cov_report: Dict[str, float] = {}
    failed: List[str] = []
    for f in factors:
        sub = fac_long[(fac_long["factor"] == f) & (fac_long["code"].isin(u_codes)) & fac_long["value"].notna()]
        cov = len(sub["code"].unique()) / max(len(u_codes), 1)
        cov_report[f] = cov
        if cov < min_cov:
            failed.append(f"{f}={cov:.1%}")
    if failed:
        raise RuntimeError(
            f"FRESHNESS GATE FAILED on {asof.date()} (threshold {min_cov:.0%}): " + ", ".join(failed)
        )
    return cov_report


def generate_daily_signal(
    target_date: str = "latest",
    holdings_path: Optional[Path] = None,
    capital: float = 10_000_000.0,
    pool_size: int = 400,
    n_stocks: int = 80,
    method: str = "stratified_ew",
    min_fresh_cov: float = 0.90,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> Path:
    ensure_dirs()
    factors, directions = _load_frozen_factors(pool_size)
    prev_w = _load_current_holdings(holdings_path)

    ch = ClickHouseClient(cfg.ch)
    asof, daily_df, fac_long = fetch_latest_snapshot_for_live(
        target_date=target_date, factors=factors, lookback_days=45, ch=ch
    )

    univ_all = apply_hard_risk_filter(build_base_universe(daily_df, pool_size=pool_size, cfg=cfg), cfg=cfg)
    univ_today = univ_all[univ_all["date"] == asof].copy()

    # Enforce Freshness Gate before producing any live orders
    cov_report = verify_freshness_gate(asof, univ_today, fac_long, factors, min_cov=min_fresh_cov)
    logger.info("Freshness gate PASSED for %s: %s", asof.date(), {k: f"{v:.1%}" for k, v in cov_report.items()})

    # Pivot latest-day factor values
    fac_piv = fac_long.pivot_table(index=["date", "code"], columns="factor", values="value", aggfunc="last").reset_index()
    z_df = preprocess_factors_cross_section(
        univ_df=univ_today, factor_panel=fac_piv, factors=factors, directions=directions, cfg=cfg
    )
    scored = compute_composite_scores(
        z_df=z_df,
        factors=factors,
        tail_factors=[f for f in TAIL_EXCLUSION_FACTORS if f in factors],
        method="EW_RANK",
        cfg=cfg,
    )

    # Benchmark industry & size for constraints
    univ_400_today = build_base_universe(daily_df[daily_df["date"] == asof], pool_size=400, cfg=cfg)
    ind_df, mv_df = compute_benchmark_industry_and_size(univ_400_today)
    bench_ind = ind_df.loc[asof].to_dict() if asof in ind_df.index else None
    b_mv_mean = float(mv_df.loc[asof, "log_mv_mean"]) if asof in mv_df.index else None
    b_mv_std = float(mv_df.loc[asof, "log_mv_std"]) if asof in mv_df.index else None

    if method == "stratified_ew":
        target_w, backups = build_l4_stratified_ew(
            scored, prev_weights=prev_w, bench_ind_weights=bench_ind, n_target=n_stocks, cfg=cfg
        )
    elif method == "score_tilt":
        target_w, backups = build_l4_score_tilt(
            scored, prev_weights=prev_w, bench_ind_weights=bench_ind, n_target=n_stocks, cfg=cfg
        )
    elif method == "lp":
        target_w, backups = build_l4_lightweight_lp(
            scored, prev_weights=prev_w, bench_ind_weights=bench_ind,
            bench_log_mv_mean=b_mv_mean, bench_log_mv_std=b_mv_std, n_target=n_stocks, cfg=cfg,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    # Assemble execution order sheet: SELL / HOLD / BUY / BACKUP (N+1..N+20)
    today_bars = daily_df[daily_df["date"] == asof].set_index("code")
    score_map = scored.set_index("code")["alpha_score"].to_dict()
    hard_map = univ_today.set_index("code")["pass_hard_filter"].to_dict()

    rows: List[Dict[str, object]] = []
    all_active = sorted(set(prev_w.keys()) | set(target_w.keys()))
    for c in all_active:
        pw = prev_w.get(c, 0.0)
        tw = target_w.get(c, 0.0)
        if pw > 1e-6 and tw <= 1e-6:
            action = "SELL"
        elif pw > 1e-6 and tw > 1e-6:
            action = "HOLD"
        else:
            action = "BUY"
        bar = today_bars.loc[c] if c in today_bars.index else None
        close_px = float(bar["close"]) if bar is not None and pd.notna(bar["close"]) else np.nan
        adv20 = float(bar["adv_20"]) if bar is not None and pd.notna(bar["adv_20"]) else np.nan
        tgt_val = capital * tw
        lots_100 = int(np.floor(tgt_val / close_px / 100.0) * 100) if (np.isfinite(close_px) and close_px > 0 and tw > 0) else 0
        risk_flags = []
        if bar is not None:
            if int(bar["is_st"]) == 1:
                risk_flags.append("ST")
            if str(bar["trade_status"]) == "停牌":
                risk_flags.append("SUSPENDED")
            if close_px < cfg.universe.min_close_price:
                risk_flags.append("LOW_PRICE")
            if not hard_map.get(c, True):
                risk_flags.append("HARD_FILTER_FAIL")
        rows.append(
            {
                "action": action,
                "code": c,
                "name": str(bar["name"]) if bar is not None else "",
                "citics_l1": str(bar["citics_l1"]) if bar is not None else "",
                "prev_weight": pw,
                "target_weight": tw,
                "alpha_score": score_map.get(c, np.nan),
                "close": close_px,
                "target_rmb": tgt_val,
                "target_shares_100lot": lots_100,
                "adv_20_M": adv20 / 1e6 if np.isfinite(adv20) else np.nan,
                "risk_flags": ",".join(risk_flags) if risk_flags else "OK",
            }
        )

    # Append top 20 backup candidates for buy-blocked rollover on T+1
    for rank_i, bc in enumerate(backups[:20], 1):
        bar = today_bars.loc[bc] if bc in today_bars.index else None
        close_px = float(bar["close"]) if bar is not None and pd.notna(bar["close"]) else np.nan
        adv20 = float(bar["adv_20"]) if bar is not None and pd.notna(bar["adv_20"]) else np.nan
        slot_val = capital / max(len(target_w), 1)
        lots_100 = int(np.floor(slot_val / close_px / 100.0) * 100) if (np.isfinite(close_px) and close_px > 0) else 0
        rows.append(
            {
                "action": f"BACKUP_{rank_i:02d}",
                "code": bc,
                "name": str(bar["name"]) if bar is not None else "",
                "citics_l1": str(bar["citics_l1"]) if bar is not None else "",
                "prev_weight": 0.0,
                "target_weight": 0.0,
                "alpha_score": score_map.get(bc, np.nan),
                "close": close_px,
                "target_rmb": slot_val,
                "target_shares_100lot": lots_100,
                "adv_20_M": adv20 / 1e6 if np.isfinite(adv20) else np.nan,
                "risk_flags": "OK",
            }
        )

    out_df = pd.DataFrame(rows)
    order_key = {"SELL": 0, "HOLD": 1, "BUY": 2}
    out_df["_ord"] = out_df["action"].map(lambda x: order_key.get(x, 3))
    out_df = out_df.sort_values(["_ord", "alpha_score"], ascending=[True, False]).drop(columns=["_ord"]).reset_index(drop=True)

    out_path = RESULTS_DIR / f"daily_signal_{asof.strftime('%Y%m%d')}_pool{pool_size}_{method}.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info(
        "Signal written to %s | SELL=%d, HOLD=%d, BUY=%d, BACKUP=%d",
        out_path,
        (out_df["action"] == "SELL").sum(),
        (out_df["action"] == "HOLD").sum(),
        (out_df["action"] == "BUY").sum(),
        out_df["action"].str.startswith("BACKUP").sum(),
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily post-close micro-cap signal generator")
    parser.add_argument("--date", default="latest", help="Signal date YYYY-MM-DD or 'latest'")
    parser.add_argument("--holdings", type=Path, default=None, help="Optional current_holdings.csv path")
    parser.add_argument("--capital", type=float, default=10_000_000.0, help="Target capital in RMB")
    parser.add_argument("--pool", type=int, default=400, choices=[400, 500])
    parser.add_argument("--n-stocks", type=int, default=80)
    parser.add_argument("--method", default="stratified_ew", choices=["stratified_ew", "score_tilt", "lp"])
    args = parser.parse_args()

    out_path = generate_daily_signal(
        target_date=args.date,
        holdings_path=args.holdings,
        capital=args.capital,
        pool_size=args.pool,
        n_stocks=args.n_stocks,
        method=args.method,
    )
    print(f"Saved daily signal to: {out_path}")


if __name__ == "__main__":
    main()
