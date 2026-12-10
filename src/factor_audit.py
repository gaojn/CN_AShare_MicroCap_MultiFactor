"""IS-only (2017-2019) single-factor audit, top-vs-tail decomposition, and orthogonal clustering.

Strict anti-leakage guarantees:
- Only uses dates inside [is_start, is_end] minus (H + 1) trading-day embargo so no
  forward return label ever touches 2020-01-02 or later.
- Computes T+1 VWAP -> T+1+H VWAP forward returns directly from daily_df.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CANDIDATE_FACTOR_SPECS,
    DEFAULT_CONFIG,
    ProjectConfig,
    get_factor_spec_map,
)


def compute_forward_vwap_returns(
    daily_df: pd.DataFrame,
    horizons: Sequence[int] = (5, 10),
) -> pd.DataFrame:
    """Compute exact tradable T+1 VWAP -> T+1+H VWAP returns directly from daily_df."""
    df = daily_df[["date", "code", "adj_vwap"]].sort_values(["code", "date"], kind="mergesort").copy()
    grp = df.groupby("code", sort=False)["adj_vwap"]
    entry = grp.shift(-1)
    out = df[["date", "code"]].copy()
    for h in horizons:
        exit_px = grp.shift(-(1 + h))
        out[f"fwd_vwap_{h}d"] = np.where((entry > 0) & (exit_px > 0), exit_px / entry - 1.0, np.nan)
    return out


def _ols_residual(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cross-sectional univariate OLS residual of y on [1, x]."""
    valid = np.isfinite(y) & np.isfinite(x)
    res = np.full_like(y, np.nan, dtype=np.float64)
    if valid.sum() < 10:
        return res
    xv = x[valid]
    yv = y[valid]
    x_mean = xv.mean()
    y_mean = yv.mean()
    denom = np.sum((xv - x_mean) ** 2)
    if denom <= 1e-12:
        res[valid] = yv - y_mean
        return res
    beta = np.sum((xv - x_mean) * (yv - y_mean)) / denom
    alpha = y_mean - beta * x_mean
    res[valid] = yv - (alpha + beta * xv)
    return res


def run_is_factor_audit(
    univ_df: pd.DataFrame,
    factor_panel: pd.DataFrame,
    daily_df: pd.DataFrame,
    factors: Optional[Sequence[str]] = None,
    horizon: int = 10,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run comprehensive strictly-IS (2017-2019) audit inside Micro400/Micro500.

    Returns:
        audit_table: One row per factor with per-year coverage, IS RankIC/ICIR,
            size-neutralized RankIC, yearly ICs (2017/2018/2019), Top-20% excess
            (Alpha selection power), Excl-Bottom-20% excess (Tail exclusion power),
            and 5d/10d rank autocorrelation (turnover proxy).
        corr_matrix: Average oriented cross-sectional rank correlation matrix in IS.
    """
    is_start = pd.Timestamp(cfg.dates.is_start)
    is_end = pd.Timestamp(cfg.dates.is_end)

    # Enforce strict H+1 trading-day embargo before OOS start (2020-01-02)
    is_dates = sorted(
        d for d in univ_df["date"].unique() if is_start <= pd.Timestamp(d) <= is_end
    )
    if len(is_dates) <= horizon + 5:
        raise ValueError("Insufficient IS trading dates for factor audit.")
    embargo_cutoff = is_dates[-(horizon + 2)]
    valid_is_dates = [d for d in is_dates if d <= embargo_cutoff]

    # Sample weekly rebalance dates (every 5th trading day) for clean autocorrelation & non-overlap
    weekly_dates = valid_is_dates[::5]
    biweekly_dates = set(weekly_dates[::2])

    horizons_unique = tuple(dict.fromkeys([5, horizon]))
    fwd = compute_forward_vwap_returns(daily_df, horizons=horizons_unique)
    sub_u = univ_df[univ_df["date"].isin(weekly_dates)][["date", "code", "log_mv"]].copy()
    sub_u = sub_u.merge(fwd, on=["date", "code"], how="left")
    sub_u = sub_u.merge(factor_panel, on=["date", "code"], how="left")
    sub_u["year"] = sub_u["date"].dt.year

    spec_map = get_factor_spec_map()
    factor_cols = list(factors) if factors is not None else [
        c for c in factor_panel.columns if c not in ("date", "code")
    ]
    ret_col = f"fwd_vwap_{horizon}d"
    ann_mult = 242.0 / float(horizon)
    yr_totals = sub_u.groupby("year").size()

    rows: List[Dict[str, object]] = []
    oriented_ranks: Dict[str, pd.Series] = {}

    for f in factor_cols:
        if f not in sub_u.columns:
            continue
        req_cols = list(dict.fromkeys(["date", "year", "code", "log_mv", "fwd_vwap_5d", ret_col, f]))
        sub = sub_u[req_cols].dropna(subset=[f, ret_col])
        if len(sub) < 1000:
            continue

        # Per-year coverage inside the micro-cap universe
        yr_cov = (sub.groupby("year").size() / yr_totals).reindex([2017, 2018, 2019]).fillna(0.0)
        min_cov = float(yr_cov.min())

        sub = sub.copy()
        sub["fp"] = sub.groupby("date")[f].rank(pct=True)
        sub["rp"] = sub.groupby("date")[ret_col].rank(pct=True)
        sub["r5p"] = sub.groupby("date")["fwd_vwap_5d"].rank(pct=True)
        sub["mvp"] = sub.groupby("date")["log_mv"].rank(pct=True)

        # Daily RankIC & size-neutralized RankIC
        ic_list = []
        ic_neu_list = []
        ic5_list = []
        mv_corr_list = []
        dates_idx = []
        for dt, g in sub.groupby("date", sort=True):
            if len(g) < 30:
                continue
            fp = g["fp"].to_numpy()
            rp = g["rp"].to_numpy()
            mvp = g["mvp"].to_numpy()
            ic_h = float(np.corrcoef(fp, rp)[0, 1])
            mv_c = float(np.corrcoef(fp, mvp)[0, 1])
            fp_res = _ols_residual(fp, g["log_mv"].to_numpy())
            valid_r = np.isfinite(fp_res)
            ic_n = float(np.corrcoef(fp_res[valid_r], rp[valid_r])[0, 1]) if valid_r.sum() >= 30 else np.nan
            r5p = g["r5p"].to_numpy()
            v5 = np.isfinite(r5p)
            ic5 = float(np.corrcoef(fp[v5], r5p[v5])[0, 1]) if v5.sum() >= 30 else np.nan
            dates_idx.append(dt)
            ic_list.append(ic_h)
            ic_neu_list.append(ic_n)
            ic5_list.append(ic5)
            mv_corr_list.append(mv_c)

        if len(ic_list) < 30:
            continue

        ic_s = pd.Series(ic_list, index=pd.DatetimeIndex(dates_idx))
        ic_neu_s = pd.Series(ic_neu_list, index=pd.DatetimeIndex(dates_idx))
        ic5_s = pd.Series(ic5_list, index=pd.DatetimeIndex(dates_idx))
        mv_c_s = pd.Series(mv_corr_list, index=pd.DatetimeIndex(dates_idx))

        # Direction locked strictly inside IS (using IS mean RankIC)
        is_dir = 1 if float(ic_s.mean()) >= 0.0 else -1
        ic_o = ic_s * is_dir
        ic_neu_o = ic_neu_s * is_dir
        ic5_o = ic5_s * is_dir
        yr_ic = ic_o.groupby(ic_o.index.year).mean()

        # Non-overlapping Top-20% (Alpha selection) vs Excl-Bottom-20% (Tail exclusion)
        sub_bi = sub[sub["date"].isin(biweekly_dates)].copy()
        sub_bi["fp_o"] = np.where(is_dir > 0, sub_bi["fp"], 1.0 - sub_bi["fp"])
        g_ew = sub_bi.groupby("date")[ret_col].mean()
        g_top = sub_bi[sub_bi["fp_o"] >= 0.8].groupby("date")[ret_col].mean()
        g_bot = sub_bi[sub_bi["fp_o"] <= 0.2].groupby("date")[ret_col].mean()
        g_ex_bot = sub_bi[sub_bi["fp_o"] > 0.2].groupby("date")[ret_col].mean()

        top20_ann = float((g_top - g_ew).mean() * ann_mult)
        excl20_ann = float((g_ex_bot - g_ew).mean() * ann_mult)
        bot20_ann = float((g_bot - g_ew).mean() * ann_mult)

        # Weekly & bi-weekly rank autocorrelation (turnover proxy)
        mat = sub.pivot(index="date", columns="code", values="fp").sort_index()
        ac5 = float(mat.corrwith(mat.shift(1), axis=1).mean())
        ac10 = float(mat.corrwith(mat.shift(2), axis=1).mean())

        spec = spec_map.get(f)
        rows.append(
            {
                "factor": f,
                "cluster": spec.cluster if spec else "other",
                "role": spec.role if spec else "alpha_selection",
                "is_dir": is_dir,
                "expected_dir": spec.expected_dir if spec else is_dir,
                "dir_consistent": (spec is None) or (is_dir == spec.expected_dir),
                "cov_2017": float(yr_cov.get(2017, 0.0)),
                "cov_2018": float(yr_cov.get(2018, 0.0)),
                "cov_2019": float(yr_cov.get(2019, 0.0)),
                "min_cov": min_cov,
                "ic_5d": float(ic5_o.mean()),
                "icir_5d": float(ic5_o.mean() / (ic5_o.std(ddof=1) + 1e-12)),
                "ic_h": float(ic_o.mean()),
                "icir_h": float(ic_o.mean() / (ic_o.std(ddof=1) + 1e-12)),
                "ic_size_neu": float(ic_neu_o.mean()),
                "icir_size_neu": float(ic_neu_o.mean() / (ic_neu_o.std(ddof=1) + 1e-12)),
                "ic_2017": float(yr_ic.get(2017, np.nan)),
                "ic_2018": float(yr_ic.get(2018, np.nan)),
                "ic_2019": float(yr_ic.get(2019, np.nan)),
                "all3_is_pos": bool(
                    yr_ic.get(2017, -1) > 0 and yr_ic.get(2018, -1) > 0 and yr_ic.get(2019, -1) > 0
                ),
                "top20_ann": top20_ann,
                "excl20_ann": excl20_ann,
                "bot20_ann": bot20_ann,
                "mv_corr": float(mv_c_s.mean() * is_dir),
                "ac5": ac5,
                "ac10": ac10,
                "note": spec.note if spec else "",
            }
        )
        oriented_ranks[f] = sub.set_index(["date", "code"])["fp"] * is_dir

    audit_df = pd.DataFrame(rows)
    if audit_df.empty:
        return audit_df, pd.DataFrame()

    audit_df["pass_cov"] = audit_df["min_cov"] >= cfg.selection.min_yearly_coverage
    # Composite IS quality score balancing ICIR, size-neutral ICIR, turnover friendliness, and 3-yr consistency
    audit_df["is_score"] = (
        0.45 * audit_df["icir_h"]
        + 0.35 * audit_df["icir_size_neu"]
        + 0.20 * audit_df["ac5"].clip(0.0, 1.0)
    )
    audit_df = audit_df.sort_values(
        ["pass_cov", "all3_is_pos", "is_score"], ascending=[False, False, False]
    ).reset_index(drop=True)

    # Average cross-sectional pairwise rank correlation matrix in IS
    f_ordered = [f for f in audit_df["factor"].tolist() if f in oriented_ranks]
    rmat = pd.DataFrame({f: oriented_ranks[f] for f in f_ordered})
    corr_by_date = rmat.groupby(level=0).corr()
    corr_matrix = corr_by_date.groupby(level=1).mean().reindex(index=f_ordered, columns=f_ordered)
    return audit_df, corr_matrix


def select_orthogonal_factors(
    audit_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    max_per_cluster: int = 2,
    preferred_shortlist: Optional[Sequence[str]] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Select 5-8 orthogonal factors strictly from IS audit results.

    Enforces:
    - min_cov >= cfg.selection.min_yearly_coverage (default 0.85)
    - all3_is_pos == True (positive IC in 2017, 2018, and 2019)
    - pairwise |corr| < cfg.selection.max_pairwise_corr (default 0.55)
    - at most max_per_cluster factors from any single economic cluster
    - total factors <= cfg.selection.max_factors (default 8)
    """
    elig = audit_df[audit_df["pass_cov"] & audit_df["all3_is_pos"]].copy()
    if preferred_shortlist is not None:
        pref_set = set(preferred_shortlist)
        # Prioritize pre-registered shortlist while still enforcing all IS hard gates
        elig["is_pref"] = elig["factor"].isin(pref_set)
        elig = elig.sort_values(["is_pref", "is_score"], ascending=[False, False])
    else:
        elig = elig.sort_values("is_score", ascending=False)

    selected: List[str] = []
    cluster_counts: Dict[str, int] = {}
    directions: Dict[str, int] = {}

    for _, row in elig.iterrows():
        if len(selected) >= cfg.selection.max_factors:
            break
        f = str(row["factor"])
        cl = str(row["cluster"])
        if cluster_counts.get(cl, 0) >= max_per_cluster:
            continue
        # Check pairwise |corr| < threshold against already selected factors
        too_corr = False
        for sf in selected:
            if f in corr_matrix.index and sf in corr_matrix.columns:
                cval = corr_matrix.loc[f, sf]
                if np.isfinite(cval) and abs(float(cval)) >= cfg.selection.max_pairwise_corr:
                    too_corr = True
                    break
        if too_corr:
            continue
        selected.append(f)
        cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
        directions[f] = int(row["is_dir"])

    if len(selected) < cfg.selection.min_factors:
        raise RuntimeError(
            f"Only {len(selected)} factors passed IS orthogonal gates (min={cfg.selection.min_factors})."
        )
    return selected, directions
