"""End-to-end reproducible research pipeline for CN_AShare_MicroCap_MultiFactor.

Typical server workflow:
  1. Fetch unified ClickHouse caches (2016-2026):
       python3 run_pipeline.py --fetch-data
  2. Run IS (2017-2019) + OOS-1 (2020-2024) keeping Lockbox (2025-2026) locked:
       python3 run_pipeline.py --run-is --run-oos1
  3. After freezing design choices, unlock Lockbox ONCE for final evaluation:
       python3 run_pipeline.py --run-is --run-oos1 --unlock-lockbox
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.backtest_engine import (
    ExecutionSpec,
    _build_market_lookup,
    run_backtest,
    run_multibucket_backtest,
)
from src.config import (
    CANDIDATE_FACTOR_SPECS,
    CORE_ORTHOGONAL_FACTORS,
    DEFAULT_CONFIG,
    RESULTS_DIR,
    TAIL_EXCLUSION_FACTORS,
    ProjectConfig,
    ensure_dirs,
)
from src.data_loader import (
    ClickHouseClient,
    compute_causal_market_features,
    fetch_barra_exposures,
    fetch_daily_bars_by_year,
    fetch_factor_defs,
    fetch_factors,
    fetch_index_868008,
    fetch_index_constituents_868008,
    load_daily_bars,
    load_factor_panel,
)
from src.factor_audit import run_is_factor_audit, select_orthogonal_factors
from src.factor_selector import compute_composite_scores, preprocess_factors_cross_section
from src.generate_report import generate_html_report
from src.portfolio_constructor import (
    build_l1_equal_weight,
    build_l2_hard_excl_ew,
    build_l3_tail_excl_ew,
    build_l4_lightweight_lp,
    build_l4_score_tilt,
    build_l4_stratified_ew,
)
from src.stat_audit import (
    block_bootstrap_delta_sr,
    compute_barra_active_attribution,
    compute_capacity_metrics,
    compute_four_layer_waterfall,
    compute_monthly_calendar,
    compute_perf_summary,
    compute_stress_regimes,
    cscv_pbo,
    deflated_sharpe_ratio,
    newey_west_tstat,
)
from src.universe_builder import (
    apply_hard_risk_filter,
    build_base_universe,
    compute_benchmark_industry_and_size,
    reconcile_with_868008,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_pipeline")


def _index_by_date(df: pd.DataFrame) -> Dict[pd.Timestamp, pd.DataFrame]:
    return {pd.Timestamp(dt): grp for dt, grp in df.groupby("date", sort=True)}


def run_full_pipeline(
    fetch_data: bool = False,
    force_fetch: bool = False,
    unlock_lockbox: bool = False,
    skip_barra: bool = False,
    core_only: bool = False,
    pool_size: int = 400,
    n_stocks: int = 80,
    horizon: int = 10,
    aum: float = 30_000_000.0,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> Dict[str, object]:
    ensure_dirs()
    ch = ClickHouseClient(cfg.ch)
    cand_codes = list(CORE_ORTHOGONAL_FACTORS) if core_only else [s.code for s in CANDIDATE_FACTOR_SPECS]

    if fetch_data:
        logger.info("=== Step 0: Fetching unified ClickHouse caches (2016-2026) ===")
        fetch_daily_bars_by_year(2016, 2026, force=force_fetch, ch=ch)
        fetch_index_868008(force=force_fetch, ch=ch)
        fetch_index_constituents_868008(force=force_fetch, ch=ch)
        fetch_factor_defs(force=force_fetch, ch=ch)
        fetch_factors(
            factors=cand_codes,
            start_date=cfg.dates.warmup_start,
            end_date=cfg.dates.lockbox_end,
            force=force_fetch,
            ch=ch,
        )
        if not skip_barra:
            fetch_barra_exposures(
                start_date=cfg.dates.is_start,
                end_date=cfg.dates.lockbox_end,
                force=force_fetch,
                ch=ch,
            )

    eval_end = cfg.dates.lockbox_end if unlock_lockbox else cfg.dates.oos1_end
    logger.info("=== Loading daily bars [%s ~ %s] (Lockbox unlocked=%s) ===", cfg.dates.warmup_start, eval_end, unlock_lockbox)
    daily_df = compute_causal_market_features(load_daily_bars(cfg.dates.warmup_start, eval_end))
    index_df = fetch_index_868008(force=False, ch=ch)
    const_df = fetch_index_constituents_868008(force=False, ch=ch)

    # Step 1: Build Micro400 and Micro500 PIT universes + L2 Hard Risk Filter + 868008 recon
    logger.info("=== Step 1: Building PIT Micro400 / Micro500 & 868008.WI Reconciliation ===")
    recon = reconcile_with_868008(daily_df, index_df, const_df, start_date=cfg.dates.is_start, end_date=cfg.dates.oos1_end, cfg=cfg)
    logger.info("868008.WI Recon: %s", json.dumps(recon, ensure_ascii=False))

    univ_400 = apply_hard_risk_filter(build_base_universe(daily_df, pool_size=400, cfg=cfg), cfg=cfg)
    univ_main = univ_400 if pool_size == 400 else apply_hard_risk_filter(
        build_base_universe(daily_df, pool_size=pool_size, cfg=cfg), cfg=cfg
    )

    # Step 2: Strictly IS (2017-2019) Factor Audit & Orthogonal Selection
    logger.info("=== Step 2: Running strictly-IS (2017-2019) Factor Audit ===")
    factor_panel = load_factor_panel(cand_codes, univ_main)

    audit_df, corr_mat = run_is_factor_audit(
        univ_df=univ_main,
        factor_panel=factor_panel,
        daily_df=daily_df,
        factors=cand_codes,
        horizon=horizon,
        cfg=cfg,
    )
    audit_df.to_csv(RESULTS_DIR / f"is_factor_audit_pool{pool_size}.csv", index=False)
    corr_mat.to_csv(RESULTS_DIR / f"is_factor_corr_pool{pool_size}.csv")

    selected_factors, directions = select_orthogonal_factors(
        audit_df=audit_df,
        corr_matrix=corr_mat,
        cfg=cfg,
        max_per_cluster=2,
        preferred_shortlist=CORE_ORTHOGONAL_FACTORS,
    )
    logger.info("Frozen IS Orthogonal Factors (%d): %s", len(selected_factors), selected_factors)
    selected_meta = {
        "pool_size": pool_size,
        "n_stocks": n_stocks,
        "horizon": horizon,
        "selected_factors": selected_factors,
        "directions": directions,
        "recon_868008": recon,
    }
    (RESULTS_DIR / f"selected_factors_pool{pool_size}.json").write_text(
        json.dumps(selected_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Step 3: Strictly Causal Cross-Sectional Scoring (Version A natural + Version B size-neutralized check)
    logger.info("=== Step 3: Computing Causal Cross-Sectional Factor Scores ===")
    z_df = preprocess_factors_cross_section(
        univ_df=univ_main,
        factor_panel=factor_panel,
        factors=selected_factors,
        directions=directions,
        size_neutralize=False,
        cfg=cfg,
    )
    scored_ew = compute_composite_scores(
        z_df=z_df,
        factors=selected_factors,
        tail_factors=[f for f in TAIL_EXCLUSION_FACTORS if f in selected_factors],
        method="EW_RANK",
        cfg=cfg,
    )
    scored_cat = compute_composite_scores(
        z_df=z_df,
        factors=selected_factors,
        tail_factors=[f for f in TAIL_EXCLUSION_FACTORS if f in selected_factors],
        method="CAT_EW",
        cfg=cfg,
    )

    # Pre-index per-date panels & benchmark exposures for fast backtest loops
    u400_by_dt = _index_by_date(univ_400)
    umain_by_dt = _index_by_date(univ_main)
    scored_by_dt = _index_by_date(scored_ew)
    scored_cat_by_dt = _index_by_date(scored_cat)
    bench_ind_df, bench_mv_df = compute_benchmark_industry_and_size(univ_400)
    bench_ind_map = {dt: row.to_dict() for dt, row in bench_ind_df.iterrows()}
    bench_mv_map = {
        dt: (float(row["log_mv_mean"]), float(row["log_mv_std"]))
        for dt, row in bench_mv_df.iterrows()
    }

    market_lookup = _build_market_lookup(daily_df)
    all_dates = sorted(
        dt for dt in market_lookup.keys()
        if pd.Timestamp(cfg.dates.is_start) <= dt <= pd.Timestamp(eval_end)
    )
    rebal_dates = all_dates[::horizon]

    base_spec = ExecutionSpec(
        exec_price_col="adj_vwap",
        lock_mode="one_tick",
        buy_blocked_mode=cfg.portfolio.default_buy_blocked_mode,
        cost_mode="fixed",
        buy_bps=cfg.cost.baseline_buy_bps,
        sell_bps=cfg.cost.baseline_sell_bps,
        aum=aum,
    )

    # Step 4: Four-Layer Waterfall Backtests (L1a / L1b / L2 / L3 / L4)
    logger.info("=== Step 4: Running 4-Layer Waterfall Backtests (L1 -> L2 -> L3 -> L4) ===")
    res_l1_400 = run_backtest(
        daily_df, rebal_dates,
        lambda dt, pw: build_l1_equal_weight(u400_by_dt[dt]) if dt in u400_by_dt else ({}, []),
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )
    if pool_size == 400:
        res_l1 = res_l1_400
    else:
        res_l1 = run_backtest(
            daily_df, rebal_dates,
            lambda dt, pw: build_l1_equal_weight(umain_by_dt[dt]) if dt in umain_by_dt else ({}, []),
            cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
        )

    res_l2 = run_backtest(
        daily_df, rebal_dates,
        lambda dt, pw: build_l2_hard_excl_ew(umain_by_dt[dt]) if dt in umain_by_dt else ({}, []),
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )

    res_l3 = run_backtest(
        daily_df, rebal_dates,
        lambda dt, pw: build_l3_tail_excl_ew(scored_by_dt[dt], drop_pct=cfg.selection.tail_drop_pct)
        if dt in scored_by_dt else ({}, []),
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )

    def _l4_ew_builder(dt: pd.Timestamp, pw: Dict[str, float]) -> Tuple[Dict[str, float], List[str]]:
        if dt not in scored_by_dt:
            return {}, []
        return build_l4_stratified_ew(
            scored_by_dt[dt], prev_weights=pw, bench_ind_weights=bench_ind_map.get(dt),
            n_target=n_stocks, cfg=cfg,
        )

    res_l4_ew = run_backtest(
        daily_df, rebal_dates, _l4_ew_builder,
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )

    # Pure Alpha without L2 hard filter ablation (L1 -> Alpha_TopN)
    res_l4_no_hard = run_backtest(
        daily_df, rebal_dates,
        lambda dt, pw: build_l4_stratified_ew(
            scored_by_dt[dt], prev_weights=pw, bench_ind_weights=bench_ind_map.get(dt),
            n_target=n_stocks, cfg=cfg, apply_hard_filter=False,
        ) if dt in scored_by_dt else ({}, []),
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )

    # Weighting & Composite Benchmarks: Score-Tilt, Lightweight LP, CAT_EW, Multi-Bucket
    logger.info("=== Step 5: Running Weighting Benchmarks (Score-Tilt, Covariance-Free LP, CAT_EW, Multi-Bucket) ===")
    res_l4_tilt = run_backtest(
        daily_df, rebal_dates,
        lambda dt, pw: build_l4_score_tilt(
            scored_by_dt[dt], prev_weights=pw, bench_ind_weights=bench_ind_map.get(dt),
            n_target=n_stocks, cfg=cfg,
        ) if dt in scored_by_dt else ({}, []),
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )
    res_l4_lp = run_backtest(
        daily_df, rebal_dates,
        lambda dt, pw: build_l4_lightweight_lp(
            scored_by_dt[dt], prev_weights=pw, bench_ind_weights=bench_ind_map.get(dt),
            bench_log_mv_mean=bench_mv_map.get(dt, (None, None))[0],
            bench_log_mv_std=bench_mv_map.get(dt, (None, None))[1],
            n_target=n_stocks, cfg=cfg,
        ) if dt in scored_by_dt else ({}, []),
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )
    res_l4_cat = run_backtest(
        daily_df, rebal_dates,
        lambda dt, pw: build_l4_stratified_ew(
            scored_cat_by_dt[dt], prev_weights=pw, bench_ind_weights=bench_ind_map.get(dt),
            n_target=n_stocks, cfg=cfg,
        ) if dt in scored_cat_by_dt else ({}, []),
        cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
    )
    res_l4_mb = run_multibucket_backtest(
        daily_df, all_dates, horizon, _l4_ew_builder,
        cfg.dates.is_start, eval_end, spec=base_spec, n_buckets=5, market_lookup=market_lookup,
    )
    res_l4_strict_lock = run_backtest(
        daily_df, rebal_dates, _l4_ew_builder,
        cfg.dates.is_start, eval_end,
        spec=ExecutionSpec(**{**base_spec.__dict__, "lock_mode": "close_limit", "buy_blocked_mode": "cash"}),
        market_lookup=market_lookup,
    )

    # Step 6: Cost sensitivity (4 fixed tiers + 3 Sqrt-Impact AUM tiers)
    logger.info("=== Step 6: Running Cost Sensitivity & Sqrt Impact Capacity Tests ===")
    idx_ret = index_df.set_index("date")["ret"].rename("L0_868008")
    oos_mask_start = pd.Timestamp(cfg.dates.oos1_start)

    cost_rows = []
    for tier_name, b_bps, s_bps in cfg.cost.fixed_tiers:
        sp = ExecutionSpec(**{**base_spec.__dict__, "cost_mode": "fixed", "buy_bps": b_bps, "sell_bps": s_bps})
        r_c = run_backtest(daily_df, rebal_dates, _l4_ew_builder, cfg.dates.is_start, eval_end, spec=sp, market_lookup=market_lookup)
        m_oos = r_c.daily.index >= oos_mask_start
        perf = compute_perf_summary(r_c.daily.loc[m_oos, "ret"], idx_ret, r_c.daily.loc[m_oos, "turnover"])
        cost_rows.append({"cost_tier": tier_name, **perf})

    for aum_val in cfg.cost.aum_tiers:
        sp = ExecutionSpec(
            **{
                **base_spec.__dict__,
                "cost_mode": "sqrt_impact",
                "aum": aum_val,
                "sqrt_c0_buy_bps": cfg.cost.sqrt_c0_buy_bps,
                "sqrt_c0_sell_bps": cfg.cost.sqrt_c0_sell_bps,
                "sqrt_c1": cfg.cost.sqrt_c1,
            }
        )
        r_c = run_backtest(daily_df, rebal_dates, _l4_ew_builder, cfg.dates.is_start, eval_end, spec=sp, market_lookup=market_lookup)
        m_oos = r_c.daily.index >= oos_mask_start
        perf = compute_perf_summary(r_c.daily.loc[m_oos, "ret"], idx_ret, r_c.daily.loc[m_oos, "turnover"])
        cost_rows.append({"cost_tier": f"sqrt_impact_{int(aum_val / 1e6)}M", **perf})
    cost_table = pd.DataFrame(cost_rows)
    cost_table.to_csv(RESULTS_DIR / f"cost_sensitivity_pool{pool_size}.csv", index=False)

    # Step 7: Four-Layer Waterfall, CSCV PBO Grid, Statistical Audits, Barra CNE6
    logger.info("=== Step 7: Computing 4-Layer Waterfall, Statistical Audits & HTML Report ===")
    daily_delta, waterfall_yearly, max_wf_err = compute_four_layer_waterfall(
        l0_ret=idx_ret,
        l1_ret=res_l1.daily["ret"],
        l2_ret=res_l2.daily["ret"],
        l3_ret=res_l3.daily["ret"],
        l4_ret=res_l4_ew.daily["ret"],
        l1_micro400_ret=res_l1_400.daily["ret"] if pool_size != 400 else None,
    )
    if max_wf_err >= 1e-12:
        raise AssertionError(f"Waterfall identity check failed: max_abs_err={max_wf_err}")
    waterfall_yearly.to_csv(RESULTS_DIR / f"waterfall_yearly_pool{pool_size}.csv", index=False)

    # Compact N x H grid for CSCV PBO strictly on excess daily returns
    grid_excess = {}
    for gn in cfg.portfolio.grid_n:
        for gh in cfg.portfolio.grid_h:
            g_rebals = all_dates[::gh]
            r_g = run_backtest(
                daily_df, g_rebals,
                lambda dt, pw, _n=gn: build_l4_stratified_ew(
                    scored_by_dt[dt], prev_weights=pw, bench_ind_weights=bench_ind_map.get(dt),
                    n_target=_n, cfg=cfg,
                ) if dt in scored_by_dt else ({}, []),
                cfg.dates.is_start, eval_end, spec=base_spec, market_lookup=market_lookup,
            )
            grid_excess[f"N{gn}_H{gh}"] = r_g.daily["ret"] - idx_ret.reindex(r_g.daily.index)
    pbo_res = cscv_pbo(pd.DataFrame(grid_excess), n_blocks=cfg.cscv_n_blocks)

    # Summary KPIs across IS / Full OOS / Lockbox
    l4_ret = res_l4_ew.daily["ret"]
    l4_to = res_l4_ew.daily["turnover"]
    is_mask = (l4_ret.index >= pd.Timestamp(cfg.dates.is_start)) & (l4_ret.index <= pd.Timestamp(cfg.dates.is_end))
    oos_mask = l4_ret.index >= pd.Timestamp(cfg.dates.oos1_start)
    lb_mask = l4_ret.index >= pd.Timestamp(cfg.dates.lockbox_start)

    kpi_is = compute_perf_summary(l4_ret.loc[is_mask], idx_ret, l4_to.loc[is_mask])
    kpi_oos = compute_perf_summary(l4_ret.loc[oos_mask], idx_ret, l4_to.loc[oos_mask])
    kpi_lb = compute_perf_summary(l4_ret.loc[lb_mask], idx_ret, l4_to.loc[lb_mask]) if unlock_lockbox and lb_mask.sum() > 20 else None

    # Weighting comparison table (on OOS 2020+)
    variants = [
        ("L4_Stratified_EW (Main)", res_l4_ew),
        ("L4_Score_Tilt (0.6x-1.4x)", res_l4_tilt),
        ("L4_Lightweight_LP (No-Cov)", res_l4_lp),
        ("L4_CAT_EW (Cluster-Bal)", res_l4_cat),
        ("L4_MultiBucket_5x", res_l4_mb),
        ("L4_NoHardFilter (Ablation)", res_l4_no_hard),
        ("L4_StrictCloseLock+Cash", res_l4_strict_lock),
        ("L3_TailExcl_EW (Drop40%)", res_l3),
        ("L2_HardExcl_EW (RulesOnly)", res_l2),
        ("L1_Base_EW", res_l1),
    ]
    wt_rows = []
    for vname, vres in variants:
        vm = vres.daily.index >= oos_mask_start
        p = compute_perf_summary(vres.daily.loc[vm, "ret"], idx_ret, vres.daily.loc[vm, "turnover"])
        wt_rows.append({"variant": vname, **p})
    weighting_table = pd.DataFrame(wt_rows)
    weighting_table.to_csv(RESULTS_DIR / f"weighting_comparison_pool{pool_size}.csv", index=False)

    # Statistical significance suite on Full OOS
    ex_oos = (l4_ret.loc[oos_mask] - idx_ret.reindex(l4_ret.loc[oos_mask].index)).dropna()
    nw_t, nw_p = newey_west_tstat(ex_oos)
    boot = block_bootstrap_delta_sr(
        l4_ret.loc[oos_mask], idx_ret, block_size=cfg.bootstrap_block_days, n_boot=cfg.bootstrap_n, seed=cfg.random_seed
    )
    dsr = deflated_sharpe_ratio(ex_oos, n_trials=cfg.total_screened_trials_m)
    stat_tests = {
        "OOS Excess Newey-West t": nw_t,
        "OOS Excess Newey-West p": nw_p,
        "Block Bootstrap Delta-SR (vs 868008)": boot["delta_sr_obs"],
        "Block Bootstrap p (one-sided)": boot["p_val_one_sided"],
        "DSR (M=402 screened factors)": dsr["dsr"],
        "CSCV PBO (N x H excess grid)": pbo_res["pbo"],
        "868008 Recon Daily Corr (2017-2024)": recon["daily_ret_corr"],
        "868008 Constituent Overlap Mean": recon["constituent_overlap_mean"],
        "Waterfall Identity Max Error": max_wf_err,
    }

    # Stress regimes, monthly seasonality, capacity, Barra CNE6
    stress_table = compute_stress_regimes(
        {
            "L0_868008": idx_ret,
            "L1_Base": res_l1.daily["ret"],
            "L2_HardExcl": res_l2.daily["ret"],
            "L3_TailExcl": res_l3.daily["ret"],
            "L4": l4_ret,
        }
    )
    monthly_table = compute_monthly_calendar(l4_ret.loc[oos_mask], idx_ret)
    capacity_table = compute_capacity_metrics(res_l4_ew.holdings_history, daily_df, cfg.cost.max_participation_rates)

    barra_table = pd.DataFrame()
    if not skip_barra:
        try:
            b_exp, b_ret = fetch_barra_exposures(force=False, ch=ch)
            barra_table = compute_barra_active_attribution(res_l4_ew.holdings_history, univ_400, b_exp, b_ret)
            if not barra_table.empty:
                barra_table.to_csv(RESULTS_DIR / f"barra_active_pool{pool_size}.csv", index=False)
        except Exception as exc:
            logger.warning("Skipping Barra attribution (cache missing or unavailable): %s", exc)

    # Save daily NAV panel
    nav_panel = pd.DataFrame(
        {
            "L0_868008": (1.0 + idx_ret.reindex(l4_ret.index).fillna(0.0)).cumprod(),
            "L1_Base_EW": res_l1.daily["nav"],
            "L2_HardExcl_EW": res_l2.daily["nav"],
            "L3_TailExcl_EW": res_l3.daily["nav"],
            "L4_Stratified_EW": res_l4_ew.daily["nav"],
            "L4_Score_Tilt": res_l4_tilt.daily["nav"],
            "L4_Lightweight_LP": res_l4_lp.daily["nav"],
        }
    )
    nav_panel.to_parquet(RESULTS_DIR / f"nav_panel_pool{pool_size}.parquet")

    # Build relative excess curves vs 868008.WI
    excess_curves = {
        "L4 / 868008 (Main)": nav_panel["L4_Stratified_EW"] / nav_panel["L0_868008"],
        "L3 / 868008 (TailExcl)": nav_panel["L3_TailExcl_EW"] / nav_panel["L0_868008"],
        "L2 / 868008 (HardExcl)": nav_panel["L2_HardExcl_EW"] / nav_panel["L0_868008"],
        "L1 / 868008 (BaseEW)": nav_panel["L1_Base_EW"] / nav_panel["L0_868008"],
    }

    report_path = RESULTS_DIR / f"microcap_report_pool{pool_size}_N{n_stocks}_H{horizon}.html"
    selected_audit = audit_df[audit_df["factor"].isin(selected_factors)].copy()
    generate_html_report(
        output_path=report_path,
        meta={
            "benchmark": cfg.benchmark_code,
            "pool": f"Micro{pool_size} (N={n_stocks}, H={horizon}d)",
            "weighting": "市值分层规则约束等权 (主) vs Score-Tilt / 轻量LP",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
        kpi_oos=kpi_oos,
        kpi_is=kpi_is,
        kpi_lockbox=kpi_lb,
        nav_curves={
            "L4_Stratified_EW": nav_panel["L4_Stratified_EW"],
            "L3_TailExcl_EW": nav_panel["L3_TailExcl_EW"],
            "L2_HardExcl_EW": nav_panel["L2_HardExcl_EW"],
            "L0_868008": nav_panel["L0_868008"],
        },
        excess_curves=excess_curves,
        waterfall_yearly=waterfall_yearly,
        factor_table=selected_audit,
        weighting_table=weighting_table,
        cost_table=cost_table,
        stress_table=stress_table,
        monthly_table=monthly_table,
        barra_table=barra_table,
        capacity_table=capacity_table,
        stat_tests=stat_tests,
    )
    logger.info("=== Pipeline completed! HTML report saved to %s ===", report_path)
    return {
        "report_path": str(report_path),
        "kpi_is": kpi_is,
        "kpi_oos": kpi_oos,
        "kpi_lockbox": kpi_lb,
        "selected_factors": selected_factors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CN_AShare_MicroCap_MultiFactor end-to-end pipeline")
    parser.add_argument("--fetch-data", action="store_true", help="Pull/refresh ClickHouse caches before running")
    parser.add_argument("--force-fetch", action="store_true", help="Overwrite existing local parquet caches")
    parser.add_argument("--unlock-lockbox", action="store_true", help="Unlock 2025-2026 Lockbox (run ONLY once after freeze)")
    parser.add_argument("--skip-barra", action="store_true", help="Skip Barra CNE6 exposure download/attribution")
    parser.add_argument("--core-only", action="store_true", help="Fetch and audit only the 8 core IS-verified orthogonal factors (fast laptop mode)")
    parser.add_argument("--pool", type=int, default=400, choices=[400, 500], help="Base micro-cap universe size (400 or 500)")
    parser.add_argument("--n-stocks", type=int, default=80, help="Target number of stocks in L4 portfolio")
    parser.add_argument("--horizon", type=int, default=10, help="Rebalance horizon in trading days (5, 10, 20)")
    parser.add_argument("--aum", type=float, default=30_000_000.0, help="Reference AUM in RMB")
    args = parser.parse_args()

    out = run_full_pipeline(
        fetch_data=args.fetch_data,
        force_fetch=args.force_fetch,
        unlock_lockbox=args.unlock_lockbox,
        skip_barra=args.skip_barra,
        core_only=args.core_only,
        pool_size=args.pool,
        n_stocks=args.n_stocks,
        horizon=args.horizon,
        aum=args.aum,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
