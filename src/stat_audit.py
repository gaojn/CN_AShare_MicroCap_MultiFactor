"""Statistical significance, 4-layer Exclusion-vs-Alpha waterfall, Barra CNE6 attribution, and capacity audit."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from src.config import DEFAULT_CONFIG, STRESS_REGIMES, ProjectConfig


def compute_perf_summary(
    ret: pd.Series,
    bench_ret: Optional[pd.Series] = None,
    turnover: Optional[pd.Series] = None,
    periods_per_year: float = 242.0,
) -> Dict[str, float]:
    """Compute core annualized absolute and benchmark-relative performance metrics."""
    r = ret.dropna().astype(np.float64)
    if len(r) < 5:
        return {}
    nav = (1.0 + r).cumprod()
    n_days = len(r)
    ann_ret = float(nav.iloc[-1] ** (periods_per_year / n_days) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())

    out: Dict[str, float] = {
        "n_days": float(n_days),
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "ann_turnover_2way": float(turnover.reindex(r.index).fillna(0.0).mean() * periods_per_year)
        if turnover is not None
        else np.nan,
    }

    if bench_ret is not None:
        aligned = pd.concat([r.rename("s"), bench_ret.rename("b")], axis=1).dropna()
        if len(aligned) >= 5:
            ex = aligned["s"] - aligned["b"]
            ex_nav = (1.0 + ex).cumprod()
            s_nav = (1.0 + aligned["s"]).cumprod()
            b_nav = (1.0 + aligned["b"]).cumprod()
            s_ann = float(s_nav.iloc[-1] ** (periods_per_year / len(aligned)) - 1.0)
            b_ann = float(b_nav.iloc[-1] ** (periods_per_year / len(aligned)) - 1.0)
            # Arithmetic excess annualized (additive for waterfall) & geometric excess
            ex_ann_arith = float(ex.mean() * periods_per_year)
            ex_ann_geom = float((1.0 + s_ann) / (1.0 + b_ann) - 1.0) if (1.0 + b_ann) > 1e-8 else s_ann - b_ann
            te = float(ex.std(ddof=1) * np.sqrt(periods_per_year))
            ir = ex_ann_arith / te if te > 1e-12 else 0.0
            ex_dd = ex_nav / ex_nav.cummax() - 1.0
            nw_t, nw_p = newey_west_tstat(ex)

            # Calendar year win rate
            yr_s = (1.0 + aligned["s"]).groupby(aligned.index.year).prod() - 1.0
            yr_b = (1.0 + aligned["b"]).groupby(aligned.index.year).prod() - 1.0
            yr_ex = yr_s - yr_b
            yr_win_rate = float((yr_ex > 0).mean()) if len(yr_ex) > 0 else np.nan

            out.update(
                {
                    "bench_ann_ret": b_ann,
                    "excess_ann_geom": ex_ann_geom,
                    "excess_ann_arith": ex_ann_arith,
                    "tracking_error": te,
                    "ir": ir,
                    "max_excess_dd": float(ex_dd.min()),
                    "nw_t": nw_t,
                    "nw_p": nw_p,
                    "yearly_win_rate": yr_win_rate,
                    "n_years": float(len(yr_ex)),
                }
            )
    return out


def compute_four_layer_waterfall(
    l0_ret: pd.Series,
    l1_ret: pd.Series,
    l2_ret: pd.Series,
    l3_ret: pd.Series,
    l4_ret: pd.Series,
    l1_micro400_ret: Optional[pd.Series] = None,
    periods_per_year: float = 242.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Decompose total daily excess return (L4 - L0) into exact additive Exclusion vs Alpha layers.

    Layers:
      - L0: 868008.WI official total return index
      - L1: Investable equal-weight base universe (Micro400_EW or Micro500_EW)
            If l1_micro400_ret is provided alongside Micro500_EW as l1_ret:
              delta_1a = Micro400_EW - L0  (rebalance frequency & friction)
              delta_1b = Micro500_EW - Micro400_EW (500 vs 400 size-tier spread)
      - L2: Rule-based hard risk exclusion EW (delta_2 = L2 - L1)
      - L3: Factor tail exclusion EW (delta_3 = L3 - L2; delta_excl = L3 - L1 = delta_2 + delta_3)
      - L4: Alpha Top-N selection (delta_4 = L4 - L3)

    Returns:
      daily_delta: Daily excess return dataframe with exact identity check.
      yearly_table: Year-by-year (2017-2026) and regime summary table.
      max_abs_err: Maximum absolute identity error |L4 - L0 - sum(deltas)| (must be < 1e-12).
    """
    cols = {
        "L0": l0_ret,
        "L1": l1_ret,
        "L2": l2_ret,
        "L3": l3_ret,
        "L4": l4_ret,
    }
    if l1_micro400_ret is not None:
        cols["L1_400"] = l1_micro400_ret
    panel = pd.concat(cols, axis=1).dropna()

    d = pd.DataFrame(index=panel.index)
    if "L1_400" in panel.columns:
        d["delta_1a_rebal_cost"] = panel["L1_400"] - panel["L0"]
        d["delta_1b_pool_500_400"] = panel["L1"] - panel["L1_400"]
        d["delta_1_base_spread"] = d["delta_1a_rebal_cost"] + d["delta_1b_pool_500_400"]
    else:
        d["delta_1a_rebal_cost"] = panel["L1"] - panel["L0"]
        d["delta_1b_pool_500_400"] = 0.0
        d["delta_1_base_spread"] = d["delta_1a_rebal_cost"]

    d["delta_2_hard_excl"] = panel["L2"] - panel["L1"]
    d["delta_3_tail_excl"] = panel["L3"] - panel["L2"]
    d["delta_excl_total"] = panel["L3"] - panel["L1"]
    d["delta_4_alpha_select"] = panel["L4"] - panel["L3"]
    d["total_excess_L4_L0"] = panel["L4"] - panel["L0"]

    reconstructed = (
        d["delta_1_base_spread"]
        + d["delta_2_hard_excl"]
        + d["delta_3_tail_excl"]
        + d["delta_4_alpha_select"]
    )
    max_abs_err = float((d["total_excess_L4_L0"] - reconstructed).abs().max()) if len(d) else 0.0

    # Build annual + regime summary table (using exact annualized arithmetic daily excess + compound total return)
    def _agg_slice(sub_d: pd.DataFrame, sub_p: pd.DataFrame, label: str, annualize: bool) -> Dict[str, object]:
        mult = periods_per_year if annualize else float(len(sub_d))
        l0_tot = float((1.0 + sub_p["L0"]).prod() - 1.0)
        l4_tot = float((1.0 + sub_p["L4"]).prod() - 1.0)
        ex = sub_d["total_excess_L4_L0"]
        te = float(ex.std(ddof=1) * np.sqrt(periods_per_year)) if len(ex) > 2 else np.nan
        ir = float((ex.mean() * periods_per_year) / te) if (np.isfinite(te) and te > 1e-12) else np.nan
        return {
            "period": label,
            "n_days": int(len(sub_d)),
            "L0_868008_ret": l0_tot if not annualize else float((1.0 + l0_tot) ** (periods_per_year / len(sub_d)) - 1.0),
            "L4_strategy_ret": l4_tot if not annualize else float((1.0 + l4_tot) ** (periods_per_year / len(sub_d)) - 1.0),
            "geom_excess_L4_L0": (l4_tot - l0_tot) if not annualize else float(
                ((1.0 + l4_tot) ** (periods_per_year / len(sub_d)) - 1.0)
                - ((1.0 + l0_tot) ** (periods_per_year / len(sub_d)) - 1.0)
            ),
            "delta_1a_rebal_cost": float(sub_d["delta_1a_rebal_cost"].mean() * mult),
            "delta_1b_pool_500_400": float(sub_d["delta_1b_pool_500_400"].mean() * mult),
            "delta_2_hard_excl": float(sub_d["delta_2_hard_excl"].mean() * mult),
            "delta_3_tail_excl": float(sub_d["delta_3_tail_excl"].mean() * mult),
            "delta_excl_total": float(sub_d["delta_excl_total"].mean() * mult),
            "delta_4_alpha_select": float(sub_d["delta_4_alpha_select"].mean() * mult),
            "total_excess_arith": float(sub_d["total_excess_L4_L0"].mean() * mult),
            "te_ann": te,
            "ir": ir,
        }

    rows: List[Dict[str, object]] = []
    # Calendar years (cumulative within each year, exact additive sum)
    for yr in sorted(d.index.year.unique()):
        m = d.index.year == yr
        rows.append(_agg_slice(d.loc[m], panel.loc[m], str(yr), annualize=False))

    # Sub-period annualized summaries
    periods = [
        ("IS (2017-2019)", "2017-01-01", "2019-12-31"),
        ("OOS-1 (2020-2024)", "2020-01-01", "2024-12-31"),
        ("Lockbox (2025-2026)", "2025-01-01", "2026-12-31"),
        ("Full OOS (2020-2026)", "2020-01-01", "2026-12-31"),
        ("Full Sample (2017-2026)", "2017-01-01", "2026-12-31"),
    ]
    for label, s_dt, e_dt in periods:
        m = (d.index >= pd.Timestamp(s_dt)) & (d.index <= pd.Timestamp(e_dt))
        if m.sum() >= 10:
            rows.append(_agg_slice(d.loc[m], panel.loc[m], label, annualize=True))

    yearly_table = pd.DataFrame(rows)
    return d, yearly_table, max_abs_err


def newey_west_tstat(series: pd.Series, max_lag: Optional[int] = None) -> Tuple[float, float]:
    """Newey-West HAC t-statistic and two-sided p-value for mean(series) == 0."""
    x = series.dropna().to_numpy(dtype=np.float64)
    n = len(x)
    if n < 10:
        return np.nan, np.nan
    mean = float(x.mean())
    e = x - mean
    lag = max_lag if max_lag is not None else int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lag = max(1, min(lag, n - 2))

    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        cov = float(np.dot(e[k:], e[:-k]) / n)
        var += 2.0 * w * cov
    se = np.sqrt(max(var, 1e-18) / n)
    t_stat = mean / se if se > 1e-18 else 0.0
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
    return float(t_stat), p_val


def block_bootstrap_delta_sr(
    strat_ret: pd.Series,
    bench_ret: pd.Series,
    block_size: int = 20,
    n_boot: int = 2000,
    seed: int = 42,
    periods_per_year: float = 242.0,
) -> Dict[str, float]:
    """Circular block bootstrap p-value for SR(strategy) > SR(benchmark)."""
    aligned = pd.concat([strat_ret.rename("s"), bench_ret.rename("b")], axis=1).dropna()
    n = len(aligned)
    if n < block_size * 2:
        return {"delta_sr_obs": np.nan, "p_val_one_sided": np.nan, "ci_low": np.nan, "ci_high": np.nan}

    s = aligned["s"].to_numpy(dtype=np.float64)
    b = aligned["b"].to_numpy(dtype=np.float64)
    sq = np.sqrt(periods_per_year)

    def _sr(arr: np.ndarray) -> float:
        sd = arr.std(ddof=1)
        return float(arr.mean() / sd * sq) if sd > 1e-12 else 0.0

    obs_diff = _sr(s) - _sr(b)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    diffs = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(st + np.arange(block_size)) % n for st in starts])[:n]
        diffs[i] = _sr(s[idx]) - _sr(b[idx])

    # Studentized / centered one-sided p-value for H0: delta_SR <= 0
    centered = diffs - diffs.mean()
    p_one = float(np.mean(centered >= obs_diff))
    return {
        "delta_sr_obs": float(obs_diff),
        "p_val_one_sided": p_one,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def deflated_sharpe_ratio(
    ret: pd.Series,
    n_trials: int = DEFAULT_CONFIG.total_screened_trials_m,
    periods_per_year: float = 242.0,
) -> Dict[str, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio accounting for multiple testing M."""
    r = ret.dropna().to_numpy(dtype=np.float64)
    n = len(r)
    if n < 20:
        return {"sr_ann": np.nan, "sr_star_ann": np.nan, "dsr": np.nan}

    sd = float(r.std(ddof=1))
    sr_daily = float(r.mean() / sd) if sd > 1e-12 else 0.0
    sr_ann = sr_daily * np.sqrt(periods_per_year)

    sk = float(skew(r))
    ku = float(kurtosis(r, fisher=False))  # Pearson kurtosis (normal = 3)

    # Expected maximum Sharpe across M independent trials under null (daily units)
    m = max(int(n_trials), 1)
    if m == 1:
        sr0_daily = 0.0
    else:
        euler = 0.5772156649
        z1 = norm.ppf(1.0 - 1.0 / m)
        z2 = norm.ppf(1.0 - 1.0 / (m * np.e))
        # Cross-trial SR variance approximated as 1/(n-1) under null
        sr_std_trials = np.sqrt(1.0 / max(n - 1, 1))
        sr0_daily = sr_std_trials * ((1.0 - euler) * z1 + euler * z2)

    denom_var = max(1.0 - sk * sr_daily + ((ku - 1.0) / 4.0) * (sr_daily ** 2), 1e-8)
    z_stat = (sr_daily - sr0_daily) * np.sqrt(n - 1) / np.sqrt(denom_var)
    dsr = float(norm.cdf(z_stat))
    return {
        "sr_ann": float(sr_ann),
        "sr_star_ann": float(sr0_daily * np.sqrt(periods_per_year)),
        "dsr": dsr,
        "n_trials_m": float(m),
    }


def cscv_pbo(
    excess_ret_matrix: pd.DataFrame,
    n_blocks: int = DEFAULT_CONFIG.cscv_n_blocks,
    periods_per_year: float = 242.0,
) -> Dict[str, float]:
    """Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting (PBO).

    Operates strictly on EXCESS daily returns (strategy_i - benchmark), not high-beta absolute returns.
    """
    mat = excess_ret_matrix.dropna(how="any").to_numpy(dtype=np.float64)
    n_obs, n_strats = mat.shape
    if n_strats < 2 or n_obs < n_blocks * 10:
        return {"pbo": np.nan, "n_combos": 0.0, "n_strats": float(n_strats), "median_oos_ir": np.nan}

    s = n_blocks if n_blocks % 2 == 0 else n_blocks + 1
    blk_len = n_obs // s
    trimmed = mat[: blk_len * s]
    blocks = [trimmed[i * blk_len : (i + 1) * blk_len] for i in range(s)]

    sq = np.sqrt(periods_per_year)
    logits = []
    oos_irs = []
    all_idx = set(range(s))

    for train_idx in combinations(range(s), s // 2):
        test_idx = sorted(all_idx - set(train_idx))
        tr = np.vstack([blocks[i] for i in train_idx])
        te = np.vstack([blocks[i] for i in test_idx])

        tr_ir = tr.mean(axis=0) / np.where(tr.std(axis=0, ddof=1) > 1e-12, tr.std(axis=0, ddof=1), 1e12) * sq
        te_ir = te.mean(axis=0) / np.where(te.std(axis=0, ddof=1) > 1e-12, te.std(axis=0, ddof=1), 1e12) * sq

        best_is = int(np.argmax(tr_ir))
        best_oos_ir = float(te_ir[best_is])
        oos_irs.append(best_oos_ir)

        # Relative rank of IS-winner in OOS: w_bar in (0, 1)
        rank_oos = float(np.sum(te_ir <= best_oos_ir)) / float(n_strats + 1)
        rank_oos = min(max(rank_oos, 1e-6), 1.0 - 1e-6)
        logits.append(np.log(rank_oos / (1.0 - rank_oos)))

    logits_arr = np.array(logits, dtype=np.float64)
    return {
        "pbo": float(np.mean(logits_arr <= 0.0)),
        "n_combos": float(len(logits_arr)),
        "n_strats": float(n_strats),
        "median_oos_ir": float(np.median(oos_irs)),
    }


def compute_stress_regimes(
    nav_series_map: Dict[str, pd.Series],
    regimes: Dict[str, Tuple[str, str]] = STRESS_REGIMES,
) -> pd.DataFrame:
    """Evaluate strategy, layers, and 868008.WI across key historical micro-cap stress periods."""
    rows = []
    for name, (s_dt, e_dt) in regimes.items():
        rec: Dict[str, object] = {"regime": name, "start": s_dt, "end": e_dt}
        for label, ret_s in nav_series_map.items():
            sub = ret_s[(ret_s.index >= pd.Timestamp(s_dt)) & (ret_s.index <= pd.Timestamp(e_dt))].dropna()
            rec[label] = float((1.0 + sub).prod() - 1.0) if len(sub) > 0 else np.nan
        if "L4" in rec and "L0_868008" in rec and np.isfinite(rec["L4"]) and np.isfinite(rec["L0_868008"]):
            rec["excess_L4_vs_868008"] = float(rec["L4"] - rec["L0_868008"])
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_monthly_calendar(
    strat_ret: pd.Series,
    bench_ret: pd.Series,
) -> pd.DataFrame:
    """Jan-Dec monthly seasonality table (highlights Jan pre-announcement and Apr report seasons)."""
    aligned = pd.concat([strat_ret.rename("s"), bench_ret.rename("b")], axis=1).dropna()
    ym = aligned.groupby([aligned.index.year, aligned.index.month]).apply(
        lambda g: pd.Series(
            {
                "s_ret": float((1.0 + g["s"]).prod() - 1.0),
                "b_ret": float((1.0 + g["b"]).prod() - 1.0),
                "excess": float((1.0 + g["s"]).prod() - (1.0 + g["b"]).prod()),
            }
        )
    )
    ym.index.names = ["year", "month"]
    ym = ym.reset_index()
    out = (
        ym.groupby("month")
        .agg(
            n_years=("year", "count"),
            mean_strat=("s_ret", "mean"),
            mean_bench=("b_ret", "mean"),
            mean_excess=("excess", "mean"),
            win_rate=("excess", lambda s: float((s > 0).mean())),
            worst_excess=("excess", "min"),
        )
        .reset_index()
    )
    return out


def compute_barra_active_attribution(
    holdings_hist: Dict[pd.Timestamp, Dict[str, float]],
    bench_univ_df: pd.DataFrame,
    barra_exp_df: pd.DataFrame,
    barra_ret_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute active Barra CNE6 style exposures (Portfolio minus Micro400/500 EW) and style contribution."""
    if barra_exp_df is None or barra_exp_df.empty or not holdings_hist:
        return pd.DataFrame()

    # Pivot barra exposures on rebalance dates only for speed
    rebal_dates = sorted(holdings_hist.keys())
    exp_sub = barra_exp_df[barra_exp_df["date"].isin(rebal_dates)].copy()
    if exp_sub.empty:
        return pd.DataFrame()

    piv = exp_sub.pivot_table(index=["date", "code"], columns="factor_name", values="zscore", aggfunc="last")
    styles = list(piv.columns)

    bench_by_date = bench_univ_df.groupby("date")["code"].apply(list).to_dict()
    rows = []
    for dt in rebal_dates:
        if dt not in piv.index.get_level_values(0):
            continue
        day_exp = piv.loc[dt]
        pw = holdings_hist[dt]
        b_codes = bench_by_date.get(dt, [])
        if not pw or not b_codes:
            continue

        # Portfolio weighted exposure
        p_codes = [c for c in pw.keys() if c in day_exp.index]
        b_valid = [c for c in b_codes if c in day_exp.index]
        if len(p_codes) < 10 or len(b_valid) < 50:
            continue

        w_vec = np.array([pw[c] for c in p_codes], dtype=np.float64)
        w_vec = w_vec / w_vec.sum()
        p_exp = day_exp.loc[p_codes].fillna(0.0).to_numpy().T @ w_vec
        b_exp = day_exp.loc[b_valid].fillna(0.0).mean(axis=0).to_numpy()
        active = p_exp - b_exp

        rec = {"date": dt, "coverage_port": len(p_codes) / len(pw)}
        for st, val, pv, bv in zip(styles, active, p_exp, b_exp):
            rec[f"active_{st}"] = float(val)
            rec[f"port_{st}"] = float(pv)
            rec[f"bench_{st}"] = float(bv)
        rows.append(rec)

    if not rows:
        return pd.DataFrame()

    res_df = pd.DataFrame(rows).set_index("date")
    summary = []
    for st in styles:
        summary.append(
            {
                "style": st,
                "port_mean_z": float(res_df[f"port_{st}"].mean()),
                "bench_mean_z": float(res_df[f"bench_{st}"].mean()),
                "active_mean_z": float(res_df[f"active_{st}"].mean()),
                "active_std_z": float(res_df[f"active_{st}"].std(ddof=1)),
                "coverage_mean": float(res_df["coverage_port"].mean()),
            }
        )
    return pd.DataFrame(summary).sort_values("active_mean_z", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def compute_capacity_metrics(
    holdings_hist: Dict[pd.Timestamp, Dict[str, float]],
    daily_df: pd.DataFrame,
    participation_rates: Sequence[float] = (0.05, 0.10),
) -> pd.DataFrame:
    """Estimate single-day executable AUM capacity (median & 2024.02 trough) under 5%/10% ADV_20 cap."""
    if not holdings_hist:
        return pd.DataFrame()
    rebal_dates = sorted(holdings_hist.keys())
    adv_sub = daily_df[daily_df["date"].isin(rebal_dates)][["date", "code", "adv_20"]]
    adv_map = adv_sub.set_index(["date", "code"])["adv_20"].to_dict()

    records = []
    for dt in rebal_dates:
        wmap = holdings_hist[dt]
        if not wmap:
            continue
        # Bottleneck stock capacity: min_i (rate * adv_20_i / w_i), and 10th percentile robust cap
        ratios = []
        for c, w in wmap.items():
            if w <= 1e-6:
                continue
            adv = adv_map.get((dt, c), np.nan)
            if np.isfinite(adv) and adv > 0:
                ratios.append(adv / w)
        if not ratios:
            continue
        arr = np.array(ratios, dtype=np.float64)
        rec: Dict[str, object] = {"date": dt}
        for r in participation_rates:
            pct = int(round(r * 100))
            rec[f"cap_p10_{pct}pct_rmb"] = float(np.percentile(arr, 10) * r)
            rec[f"cap_med_{pct}pct_rmb"] = float(np.median(arr) * r)
        records.append(rec)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    crash = df[(df["date"] >= pd.Timestamp("2024-01-15")) & (df["date"] <= pd.Timestamp("2024-02-29"))]
    rows = []
    for r in participation_rates:
        pct = int(round(r * 100))
        c_p10 = f"cap_p10_{pct}pct_rmb"
        c_med = f"cap_med_{pct}pct_rmb"
        rows.append(
            {
                "participation_rate": f"{pct}% ADV_20",
                "hist_median_p10_cap_M": float(df[c_p10].median() / 1e6),
                "hist_median_med_cap_M": float(df[c_med].median() / 1e6),
                "crash_2024Feb_p10_cap_M": float(crash[c_p10].min() / 1e6) if not crash.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)
