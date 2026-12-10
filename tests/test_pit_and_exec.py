"""10 Red-Line PIT, Execution, Attribution, and Integrity Unit Tests.

Run locally or on the target Linux server with:
    pytest -v tests/test_pit_and_exec.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from src.backtest_engine import ExecutionSpec, run_backtest
from src.config import DEFAULT_CONFIG
from src.data_loader import _normalize_daily_bars_df, compute_causal_market_features
from src.factor_audit import run_is_factor_audit, select_orthogonal_factors
from src.factor_selector import compute_composite_scores, preprocess_factors_cross_section
from src.generate_report import generate_html_report, validate_html_integrity
from src.portfolio_constructor import (
    build_l4_lightweight_lp,
    build_l4_score_tilt,
    build_l4_stratified_ew,
)
from src.stat_audit import compute_four_layer_waterfall, cscv_pbo, deflated_sharpe_ratio, newey_west_tstat
from src.universe_builder import apply_hard_risk_filter, build_base_universe, reconcile_with_868008


def _make_synthetic_market(n_days: int = 80, n_stocks: int = 60, seed: int = 7) -> pd.DataFrame:
    """Create deterministic synthetic A-share daily panel spanning MAIN / CHINEXT / STAR."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-05-01", periods=n_days)
    codes = []
    for i in range(n_stocks):
        if i % 3 == 0:
            codes.append(f"00{i:04d}.SZ")
        elif i % 3 == 1:
            codes.append(f"30{i:04d}.SZ")
        else:
            codes.append(f"688{i:03d}.SH")

    inds = ["机械", "电子", "化工", "医药", "计算机", "基础化工"]
    rows = []
    px = np.full(n_stocks, 10.0)
    mv = np.linspace(1.0e9, 4.0e9, n_stocks)
    for dt in dates:
        rets = rng.normal(0.0005, 0.02, size=n_stocks)
        pre = px.copy()
        px = np.maximum(pre * (1.0 + rets), 1.6)
        mv = mv * (1.0 + rets)
        for i, c in enumerate(codes):
            lim = 0.20 if (c.startswith("30") or c.startswith("688")) else 0.10
            rows.append(
                {
                    "date": dt,
                    "code": c,
                    "open": pre[i] * (1.0 + rets[i] * 0.4),
                    "high": px[i] * 1.01,
                    "low": px[i] * 0.99,
                    "close": px[i],
                    "pre_close": pre[i],
                    "vwap": px[i],
                    "adj_factor": 2.0,
                    "adj_open": pre[i] * (1.0 + rets[i] * 0.4) * 2.0,
                    "adj_high": px[i] * 1.01 * 2.0,
                    "adj_low": px[i] * 0.99 * 2.0,
                    "adj_close": px[i] * 2.0,
                    "adj_pre_close": pre[i] * 2.0,
                    "adj_vwap": px[i] * 2.0,
                    "ret_close": rets[i],
                    "limit_up": round(pre[i] * (1.0 + lim), 2),
                    "limit_down": round(pre[i] * (1.0 - lim), 2),
                    "trade_status": "交易",
                    "total_mv": mv[i],
                    "float_mv": mv[i] * 0.8,
                    "amount": 5e7,
                    "volume": 5e6,
                    "turn": 2.0,
                    "oper_rev_ttm": 5e8,
                    "net_profit_ttm": 2e7,
                    "net_assets": 8e8,
                    "citics_l1": inds[i % len(inds)],
                    "is_st": 0,
                    "name": f"STK{i}",
                    "list_date": "20180101",
                    "delist_date": "20991231",
                }
            )
    return compute_causal_market_features(pd.DataFrame(rows))


def test_01_868008_reconciliation_identity() -> None:
    """Red-line 1: Bottom-N daily-rebalanced reconstruction matches exact synthetic 868008 benchmark."""
    daily = _make_synthetic_market(n_days=30, n_stocks=50, seed=11)
    # Build exact daily-rebalanced Bottom-400 (here all 50 eligible) benchmark return
    univ = build_base_universe(daily, pool_size=400, include_suspended_for_recon=True)
    dates = sorted(daily["date"].unique())
    idx_rows = []
    for i in range(1, len(dates)):
        prev_codes = set(univ[univ["date"] == dates[i - 1]]["code"])
        day_r = daily[(daily["date"] == dates[i]) & (daily["code"].isin(prev_codes))]["ret_close"].mean()
        idx_rows.append({"date": dates[i], "ret": day_r})
    index_df = pd.DataFrame(idx_rows)
    const_df = univ[univ["date"] == dates[-1]][["date", "code"]].copy()

    rec = reconcile_with_868008(
        daily, index_df, const_df,
        start_date=str(dates[0].date()), end_date=str(dates[-1].date()),
    )
    assert rec["daily_ret_corr"] > 0.9999
    assert rec["constituent_overlap_mean"] == pytest.approx(1.0, abs=1e-9)


def test_02_truncation_invariance_zero_lookahead() -> None:
    """Red-line 2: Truncating panel at 2023-06-30 produces identical cross-sectional scores (<1e-12)."""
    daily = _make_synthetic_market(n_days=70, n_stocks=50, seed=22)
    rng = np.random.default_rng(22)
    fac = daily[["date", "code"]].copy()
    factors = ["f1", "f2", "f3", "f4", "f5"]
    for f in factors:
        fac[f] = rng.normal(0.0, 1.0, size=len(fac))
    dirs = {f: 1 for f in factors}

    univ_full = build_base_universe(daily, pool_size=50)
    z_full = preprocess_factors_cross_section(univ_full, fac, factors, dirs)
    sc_full = compute_composite_scores(z_full, factors, method="EW_RANK")

    cutoff = pd.Timestamp("2023-06-30")
    daily_cut = daily[daily["date"] <= cutoff].copy()
    fac_cut = fac[fac["date"] <= cutoff].copy()
    univ_cut = build_base_universe(daily_cut, pool_size=50)
    z_cut = preprocess_factors_cross_section(univ_cut, fac_cut, factors, dirs)
    sc_cut = compute_composite_scores(z_cut, factors, method="EW_RANK")

    m = sc_full[sc_full["date"] <= cutoff].merge(
        sc_cut[["date", "code", "alpha_score"]], on=["date", "code"], suffixes=("_full", "_cut")
    )
    max_diff = float((m["alpha_score_full"] - m["alpha_score_cut"]).abs().max())
    assert max_diff < 1e-12


def test_03_trade_status_only_blocks_suspended() -> None:
    """Red-line 3: XD/XR/DR/N remain tradable; only trade_status == '停牌' is excluded."""
    daily = _make_synthetic_market(n_days=5, n_stocks=10, seed=33)
    dt0 = daily["date"].min()
    m = daily["date"] == dt0
    statuses = ["交易", "XD", "XR", "DR", "N", "停牌", "交易", "XD", "停牌", "交易"]
    daily.loc[m, "trade_status"] = statuses

    univ = build_base_universe(daily[m], pool_size=20)
    assert len(univ) == 8
    assert "停牌" not in set(univ["trade_status"])
    assert {"XD", "XR", "DR", "N"}.issubset(set(univ["trade_status"]))


def test_04_limit_locks_cash_conservation_and_passive_delist_carry() -> None:
    """Red-line 4: Limit-up blocks buy, 3-day limit-down after ST/exit locks sell, cash >= 0 strictly, full loss borne."""
    dates = pd.bdate_range("2024-01-02", periods=8)
    # Stock A: bought on day 1, crashes 3 consecutive one-tick limit-down days (days 3,4,5), sells on day 6
    # Stock B: one-tick limit-up on day 1 (cannot be bought -> cash held), tradable afterwards
    # Stock C: normal liquid stock
    rows = []
    px_a = [10.0, 10.0, 10.0, 9.0, 8.1, 7.29, 7.0, 7.0]
    px_b = [10.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0]
    px_c = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]

    for i, dt in enumerate(dates):
        # Stock A: days 3, 4, 5 are one-tick limit down + ST on day 2 close
        pre_a = px_a[i - 1] if i > 0 else 10.0
        ld_a = round(pre_a * 0.90, 2)
        lu_a = round(pre_a * 1.10, 2)
        is_ld_day = i in (3, 4, 5)
        rows.append(
            {
                "date": dt, "code": "000001.SZ",
                "open": ld_a if is_ld_day else px_a[i],
                "high": ld_a if is_ld_day else px_a[i] * 1.01,
                "low": ld_a if is_ld_day else px_a[i] * 0.99,
                "close": px_a[i], "pre_close": pre_a,
                "adj_open": px_a[i], "adj_close": px_a[i], "adj_vwap": px_a[i],
                "limit_up": lu_a, "limit_down": ld_a, "trade_status": "交易",
                "adv_20": 5e7, "vol_20_daily": 0.03,
            }
        )
        # Stock B: day 1 is one-tick limit up (open == low == limit_up)
        pre_b = px_b[i - 1] if i > 0 else 10.0
        lu_b = round(pre_b * 1.10, 2)
        ld_b = round(pre_b * 0.90, 2)
        is_lu_day = (i == 1)
        rows.append(
            {
                "date": dt, "code": "000002.SZ",
                "open": lu_b if is_lu_day else px_b[i],
                "high": lu_b if is_lu_day else px_b[i] * 1.01,
                "low": lu_b if is_lu_day else px_b[i] * 0.99,
                "close": px_b[i], "pre_close": pre_b,
                "adj_open": px_b[i], "adj_close": px_b[i], "adj_vwap": px_b[i],
                "limit_up": lu_b, "limit_down": ld_b, "trade_status": "交易",
                "adv_20": 5e7, "vol_20_daily": 0.03,
            }
        )
        # Stock C: normal
        rows.append(
            {
                "date": dt, "code": "000003.SZ",
                "open": px_c[i], "high": px_c[i] * 1.01, "low": px_c[i] * 0.99,
                "close": px_c[i], "pre_close": 10.0,
                "adj_open": px_c[i], "adj_close": px_c[i], "adj_vwap": px_c[i],
                "limit_up": 11.0, "limit_down": 9.0, "trade_status": "交易",
                "adv_20": 5e7, "vol_20_daily": 0.03,
            }
        )
    df = pd.DataFrame(rows)

    # Signal day 0 -> target 50% A + 50% B (B is limit-up on day 1 -> stays cash!)
    # Signal day 2 -> drop A (becomes ST), buy 100% C -> A is limit-down on days 3,4,5 so MUST remain held
    # and cash cannot go negative; C buys only with available cash (~50%), then A sells on day 6 at 7.0!
    def builder(dt: pd.Timestamp, pw: Dict[str, float]):
        if dt == dates[0]:
            return {"000001.SZ": 0.5, "000002.SZ": 0.5}, []
        if dt == dates[2]:
            return {"000003.SZ": 1.0}, []
        return {"000003.SZ": 1.0}, []

    spec = ExecutionSpec(
        exec_price_col="adj_vwap", lock_mode="one_tick", buy_blocked_mode="cash",
        cost_mode="fixed", buy_bps=0.0, sell_bps=0.0, aum=1_000_000.0,
    )
    res = run_backtest(df, [dates[0], dates[2]], builder, str(dates[0].date()), str(dates[-1].date()), spec=spec)

    assert res.total_buy_blocked == 1           # Stock B blocked on day 1
    assert res.total_sell_blocked == 3          # Stock A blocked on days 3, 4, 5
    assert (res.daily["cash_weight"] >= -1e-9).all()  # Strict cash conservation
    # Stock A bought 50% at 10.0 and forced-sold on day 6 at 7.0 -> portfolio must suffer -15% realized loss
    assert res.daily["nav"].iloc[-1] == pytest.approx(0.85, abs=1e-3)


def test_05_board_and_regime_aware_pit_risk_filter() -> None:
    """Red-line 5: Post-2024-04-30 Main Board uses 300M floor while STAR/ChiNext keep 100M; pre-2024 uses 100M."""
    rows = [
        # Post New Nine Articles (2024-05-06): 200M rev + negative profit -> MAIN excluded, STAR/CHINEXT kept!
        {"date": pd.Timestamp("2024-05-06"), "code": "600100.SH", "close": 5.0, "adv_20": 2e7, "net_assets": 1e8, "oper_rev_ttm": 2e8, "net_profit_ttm": -1e7},
        {"date": pd.Timestamp("2024-05-06"), "code": "688100.SH", "close": 5.0, "adv_20": 2e7, "net_assets": 1e8, "oper_rev_ttm": 2e8, "net_profit_ttm": -1e7},
        {"date": pd.Timestamp("2024-05-06"), "code": "300100.SZ", "close": 5.0, "adv_20": 2e7, "net_assets": 1e8, "oper_rev_ttm": 8e7, "net_profit_ttm": -1e7},
        # Pre New Nine Articles (2023-05-06): 200M rev + negative profit on MAIN -> KEPT (no policy look-ahead!)
        {"date": pd.Timestamp("2023-05-06"), "code": "600100.SH", "close": 5.0, "adv_20": 2e7, "net_assets": 1e8, "oper_rev_ttm": 2e8, "net_profit_ttm": -1e7},
        # Negative net assets -> excluded
        {"date": pd.Timestamp("2024-05-06"), "code": "000200.SZ", "close": 5.0, "adv_20": 2e7, "net_assets": -5e6, "oper_rev_ttm": 8e8, "net_profit_ttm": 1e7},
    ]
    out = apply_hard_risk_filter(pd.DataFrame(rows))
    assert out["pass_hard_filter"].tolist() == [False, True, False, True, False]


def test_06_ex_dividend_alignment_and_limit_fallback() -> None:
    """Red-line 6: Ex-dividend day adj_vwap uses same adj_factor as adj_close and fallback limit uses ex-div pre_close."""
    raw = pd.DataFrame(
        [
            {
                "TRADE_DT": "2024-06-10", "S_INFO_WINDCODE": "000001.SZ",
                "S_DQ_OPEN": 10.0, "S_DQ_HIGH": 10.2, "S_DQ_LOW": 9.9, "S_DQ_CLOSE": 10.0,
                "S_DQ_PRECLOSE": 10.0, "S_DQ_AVGPRICE": 10.0, "S_DQ_ADJFACTOR": 2.0,
                "S_DQ_ADJOPEN": 20.0, "S_DQ_ADJHIGH": 20.4, "S_DQ_ADJLOW": 19.8,
                "S_DQ_ADJCLOSE": 20.0, "S_DQ_ADJPRECLOSE": 20.0,
                "S_DQ_LIMIT": np.nan, "S_DQ_STOPPING": np.nan, "UP_DOWN_LIMIT_STATUS": 0.0,
                "S_DQ_TRADESTATUS": "XD", "S_VAL_MV": 100000.0, "S_DQ_MV": 80000.0,
                "S_DQ_AMOUNT": 50000.0, "S_DQ_VOLUME": 5e6, "S_DQ_TURN": 1.0,
                "OPER_REV_TTM": 5e8, "NET_PROFIT_PARENT_COMP_TTM": 2e7, "NET_ASSETS_TODAY": 8e8,
                "CITICS_IND_NAME_L1": "银行", "IS_ST": 0, "S_INFO_NAME": "平安银行",
                "S_INFO_LISTDATE": "20000101", "S_INFO_DELISTDATE": "20991231",
            },
            # Next day 10-for-10 split: unadjusted pre_close halves to 5.0, adj_factor doubles to 4.0
            {
                "TRADE_DT": "2024-06-11", "S_INFO_WINDCODE": "000001.SZ",
                "S_DQ_OPEN": 5.0, "S_DQ_HIGH": 5.1, "S_DQ_LOW": 4.95, "S_DQ_CLOSE": 5.0,
                "S_DQ_PRECLOSE": 5.0, "S_DQ_AVGPRICE": 5.0, "S_DQ_ADJFACTOR": 4.0,
                "S_DQ_ADJOPEN": 20.0, "S_DQ_ADJHIGH": 20.4, "S_DQ_ADJLOW": 19.8,
                "S_DQ_ADJCLOSE": 20.0, "S_DQ_ADJPRECLOSE": 20.0,
                "S_DQ_LIMIT": np.nan, "S_DQ_STOPPING": np.nan, "UP_DOWN_LIMIT_STATUS": 0.0,
                "S_DQ_TRADESTATUS": "XR", "S_VAL_MV": 100000.0, "S_DQ_MV": 80000.0,
                "S_DQ_AMOUNT": 50000.0, "S_DQ_VOLUME": 1e7, "S_DQ_TURN": 1.0,
                "OPER_REV_TTM": 5e8, "NET_PROFIT_PARENT_COMP_TTM": 2e7, "NET_ASSETS_TODAY": 8e8,
                "CITICS_IND_NAME_L1": "银行", "IS_ST": 0, "S_INFO_NAME": "平安银行",
                "S_INFO_LISTDATE": "20000101", "S_INFO_DELISTDATE": "20991231",
            },
        ]
    )
    norm = compute_causal_market_features(_normalize_daily_bars_df(raw))
    # adj_vwap remains continuous at 20.0 across split; limit_up uses ex-div pre_close 5.0 -> 5.50
    assert norm["adj_vwap"].tolist() == pytest.approx([20.0, 20.0], abs=1e-9)
    assert norm["limit_up"].iloc[1] == pytest.approx(5.50, abs=1e-9)
    assert norm["limit_down"].iloc[1] == pytest.approx(4.50, abs=1e-9)
    # Unit checks: S_VAL_MV * 1e4 -> 1e9 RMB, S_DQ_AMOUNT * 1e3 -> 5e7 RMB
    assert norm["total_mv"].iloc[0] == pytest.approx(1e9, abs=1e-3)
    assert norm["amount"].iloc[0] == pytest.approx(5e7, abs=1e-3)


def test_07_roll_icir_embargo_isolation() -> None:
    """Red-line 7: ROLL_ICIR scores at date T are strictly invariant to returns after T - (H + 1)."""
    daily = _make_synthetic_market(n_days=75, n_stocks=45, seed=77)
    rng = np.random.default_rng(77)
    fac = daily[["date", "code"]].copy()
    factors = ["f1", "f2", "f3", "f4", "f5"]
    for f in factors:
        fac[f] = rng.normal(0.0, 1.0, size=len(fac))
    dirs = {f: 1 for f in factors}

    univ = build_base_universe(daily, pool_size=45)
    z_df = preprocess_factors_cross_section(univ, fac, factors, dirs)

    h = 5
    sc1 = compute_composite_scores(z_df, factors, method="ROLL_ICIR", daily_df=daily, horizon=h)

    # Perturb prices strictly AFTER index `target_idx - (h + 1) + 1 + h = target_idx`
    dates = sorted(daily["date"].unique())
    t_idx = 50
    t_dt = dates[t_idx]
    daily_pert = daily.copy()
    daily_pert.loc[daily_pert["date"] > t_dt, "adj_vwap"] *= 3.5

    sc2 = compute_composite_scores(z_df, factors, method="ROLL_ICIR", daily_df=daily_pert, horizon=h)
    m = sc1[sc1["date"] <= t_dt].merge(
        sc2[sc2["date"] <= t_dt][["date", "code", "alpha_score"]],
        on=["date", "code"],
        suffixes=("_1", "_2"),
    )
    assert float((m["alpha_score_1"] - m["alpha_score_2"]).abs().max()) < 1e-12


def test_08_per_year_coverage_gate() -> None:
    """Red-line 8: Per-year coverage gate rejects factors missing in 2017 even if 100% covered in 2018-2019."""
    dates = pd.bdate_range("2017-01-03", "2019-12-31")
    rng = np.random.default_rng(88)
    codes = [f"00{i:04d}.SZ" for i in range(40)]
    rows = []
    for dt in dates:
        for i, c in enumerate(codes):
            px = 10.0 * (1.0 + rng.normal(0.0, 0.02))
            rows.append(
                {
                    "date": dt, "code": c, "adj_vwap": max(px, 1.0),
                    "log_mv": np.log(1e9 + i * 5e7),
                }
            )
    panel = pd.DataFrame(rows)
    fac = panel[["date", "code"]].copy()
    # f_good covered 100% every year; f_broken missing all of 2017 (like post-2018 R&D)
    fac["f_good"] = rng.normal(0.0, 1.0, size=len(fac))
    fac["f_broken"] = np.where(fac["date"].dt.year == 2017, np.nan, rng.normal(0.0, 1.0, size=len(fac)))

    audit_df, _ = run_is_factor_audit(
        univ_df=panel[["date", "code", "log_mv"]],
        factor_panel=fac,
        daily_df=panel[["date", "code", "adj_vwap"]],
        factors=["f_good", "f_broken"],
        horizon=5,
    )
    good_row = audit_df[audit_df["factor"] == "f_good"].iloc[0]
    bad_row = audit_df[audit_df["factor"] == "f_broken"].iloc[0]
    assert bool(good_row["pass_cov"]) is True
    assert bool(bad_row["pass_cov"]) is False
    assert bad_row["cov_2017"] == pytest.approx(0.0, abs=1e-9)


def test_09_waterfall_identity_and_portfolio_constructors() -> None:
    """Red-line 9: 4-Layer waterfall identity < 1e-12 & Stratified EW / Score-Tilt / LP sum to 1.0."""
    dates = pd.bdate_range("2017-01-03", "2025-12-31")
    rng = np.random.default_rng(99)
    l0 = pd.Series(rng.normal(0.0003, 0.015, len(dates)), index=dates)
    l1_400 = l0 + pd.Series(rng.normal(-0.00005, 0.002, len(dates)), index=dates)
    l1_500 = l1_400 + pd.Series(rng.normal(-0.00003, 0.001, len(dates)), index=dates)
    l2 = l1_500 + pd.Series(rng.normal(0.00008, 0.001, len(dates)), index=dates)
    l3 = l2 + pd.Series(rng.normal(0.00012, 0.0015, len(dates)), index=dates)
    l4 = l3 + pd.Series(rng.normal(0.00018, 0.002, len(dates)), index=dates)

    d_df, yr_tbl, max_err = compute_four_layer_waterfall(l0, l1_500, l2, l3, l4, l1_micro400_ret=l1_400)
    assert max_err < 1e-12
    assert "Full OOS (2020-2026)" in set(yr_tbl["period"])
    assert {"2017", "2018", "2019", "2020", "2025"}.issubset(set(yr_tbl["period"]))

    # Verify Stratified EW, Score-Tilt, and Covariance-Free LP produce valid simplex weights
    daily = _make_synthetic_market(n_days=5, n_stocks=60, seed=101)
    dt = daily["date"].iloc[-1]
    day_df = apply_hard_risk_filter(build_base_universe(daily[daily["date"] == dt], pool_size=60))
    day_df["alpha_score"] = np.linspace(-2.0, 2.0, len(day_df))
    bench_ind = day_df["citics_l1"].value_counts(normalize=True).to_dict()

    w_ew, bkp_ew = build_l4_stratified_ew(day_df, bench_ind_weights=bench_ind, n_target=20)
    w_tilt, _ = build_l4_score_tilt(day_df, bench_ind_weights=bench_ind, n_target=20)
    w_lp, _ = build_l4_lightweight_lp(
        day_df, bench_ind_weights=bench_ind,
        bench_log_mv_mean=float(day_df["log_mv"].mean()),
        bench_log_mv_std=float(day_df["log_mv"].std()),
        n_target=20,
    )
    for wmap in (w_ew, w_tilt, w_lp):
        assert sum(wmap.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(w > 0 for w in wmap.values())
    assert len(bkp_ew) > 0

    # Quick smoke checks on NW-t, DSR, CSCV PBO
    t_val, p_val = newey_west_tstat(l4 - l0)
    assert np.isfinite(t_val) and 0.0 <= p_val <= 1.0
    dsr = deflated_sharpe_ratio(l4 - l0, n_trials=402)
    assert 0.0 <= dsr["dsr"] <= 1.0
    ex_mat = pd.DataFrame({f"s{i}": l4 - l0 + rng.normal(0, 0.0005, len(dates)) for i in range(6)}, index=dates)
    pbo = cscv_pbo(ex_mat, n_blocks=6)
    assert 0.0 <= pbo["pbo"] <= 1.0


def test_10_html_report_integrity(tmp_path: Path) -> None:
    """Red-line 10: Generated offline HTML has zero NaN/None leaks and balanced SVG tags."""
    dates = pd.bdate_range("2020-01-02", periods=60)
    nav_l0 = pd.Series(np.linspace(1.0, 1.15, len(dates)), index=dates)
    nav_l4 = pd.Series(np.linspace(1.0, 1.30, len(dates)), index=dates)
    out_file = tmp_path / "test_report.html"

    wf = pd.DataFrame(
        [
            {
                "period": "Full OOS (2020-2026)", "n_days": 60,
                "L0_868008_ret": 0.15, "L4_strategy_ret": 0.30, "geom_excess_L4_L0": 0.15,
                "delta_1a_rebal_cost": -0.01, "delta_1b_pool_500_400": 0.0,
                "delta_2_hard_excl": 0.02, "delta_3_tail_excl": 0.05,
                "delta_excl_total": 0.07, "delta_4_alpha_select": 0.09,
                "total_excess_arith": 0.15, "te_ann": 0.06, "ir": 2.5,
            }
        ]
    )
    fac_tbl = pd.DataFrame([{"factor": "vwap_close_diff_20d", "min_cov": 0.99, "ic_h": 0.068, "top20_ann": 0.13, "excl20_ann": 0.04}])
    wt_tbl = pd.DataFrame([{"variant": "L4_Stratified_EW", "ann_ret": 0.30, "excess_ann_geom": 0.15, "ir": 2.5, "tracking_error": 0.06, "yearly_win_rate": 1.0}])
    cost_tbl = pd.DataFrame([{"cost_tier": "baseline_10_15bps", "ann_ret": 0.30, "excess_ann_geom": 0.15, "ir": 2.5, "tracking_error": 0.06}])
    stress_tbl = pd.DataFrame([{"regime": "2024Q1_liquidity_crash", "start": "2024-01-02", "end": "2024-02-08", "L0_868008": -0.30, "L4": -0.22}])
    mon_tbl = pd.DataFrame([{"month": 1, "n_years": 5, "mean_strat": 0.01, "mean_bench": -0.01, "mean_excess": 0.02, "win_rate": 0.8, "worst_excess": -0.01}])

    generate_html_report(
        output_path=out_file,
        meta={"benchmark": "868008.WI", "pool": "Micro400", "weighting": "Stratified EW", "generated_at": "2026-12-10"},
        kpi_oos={"excess_ann_geom": 0.15, "ir": 2.5, "yearly_win_rate": 1.0},
        kpi_is={"excess_ann_geom": 0.08, "ir": 1.4, "yearly_win_rate": 1.0},
        kpi_lockbox=None,
        nav_curves={"L4": nav_l4, "L0": nav_l0},
        excess_curves={"L4/L0": nav_l4 / nav_l0},
        waterfall_yearly=wf,
        factor_table=fac_tbl,
        weighting_table=wt_tbl,
        cost_table=cost_tbl,
        stress_table=stress_tbl,
        monthly_table=mon_tbl,
        stat_tests={"NW-t": 3.21, "DSR": 0.99, "MissingCheck": np.nan},
    )
    txt = out_file.read_text(encoding="utf-8")
    validate_html_integrity(txt)
    assert "<svg" in txt and "</svg>" in txt
