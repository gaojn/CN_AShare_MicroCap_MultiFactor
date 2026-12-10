"""Portfolio construction for all 4 waterfall layers (L1, L2, L3, L4).

Weighting routes for L4 (Alpha Top-N):
1. Mainline: Size-Stratified Constrained Equal-Weight (zero optimizer, zero covariance noise)
   - Splits eligible pool into `size_tiers` (default 4) market-cap strata to track 868008.WI size.
   - Enforces relative CITICS L1 industry cap: min(bench_w + 8%, 20%).
   - Applies 1.5x rank buffer for held positions + configurable drift handling.
2. Benchmark 1: Alpha Score-Tilt (gentle 0.5x-1.5x linear tilt around equal weight, zero covariance).
3. Benchmark 2: Covariance-Free Lightweight LP (scipy HiGHS) maximizing w'alpha - gamma*turnover
   subject to industry deviation <= +-5%, mean log_mv deviation <= 0.15 sigma, w_i <= w_max.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src.config import DEFAULT_CONFIG, ProjectConfig


def build_l1_equal_weight(univ_day: pd.DataFrame) -> Tuple[Dict[str, float], List[str]]:
    """L1: Base Micro400/Micro500 equal-weight portfolio."""
    codes = univ_day["code"].tolist()
    if not codes:
        return {}, []
    w = 1.0 / len(codes)
    return {c: w for c in codes}, codes


def build_l2_hard_excl_ew(univ_day: pd.DataFrame) -> Tuple[Dict[str, float], List[str]]:
    """L2: Equal-weight all stocks surviving PIT hard risk filter (zero alpha factors)."""
    elig = univ_day[univ_day["pass_hard_filter"]] if "pass_hard_filter" in univ_day.columns else univ_day
    codes = elig["code"].tolist()
    if not codes:
        return {}, []
    w = 1.0 / len(codes)
    return {c: w for c in codes}, codes


def build_l3_tail_excl_ew(
    scored_day: pd.DataFrame,
    drop_pct: float = DEFAULT_CONFIG.selection.tail_drop_pct,
    score_col: str = "tail_score",
) -> Tuple[Dict[str, float], List[str]]:
    """L3: Drop worst `drop_pct` by tail/composite score and equal-weight remaining stocks."""
    elig = scored_day.dropna(subset=[score_col]).copy()
    if "pass_hard_filter" in elig.columns:
        elig = elig[elig["pass_hard_filter"]]
    if elig.empty:
        return {}, []
    elig = elig.sort_values([score_col, "code"], ascending=[False, True], kind="mergesort")
    keep_n = max(1, int(round(len(elig) * (1.0 - drop_pct))))
    kept = elig.iloc[:keep_n]["code"].tolist()
    w = 1.0 / len(kept)
    return {c: w for c in kept}, kept


def _select_stratified_names(
    elig: pd.DataFrame,
    prev_holdings: Dict[str, float],
    n_target: int,
    n_tiers: int,
    buffer_mult: float,
    ind_caps: Dict[str, float],
) -> Tuple[List[str], List[str]]:
    """Select N stocks via market-cap stratification + 1.5x rank buffer + relative industry cap.

    Returns:
        selected_codes: Ordered list of up to n_target chosen stocks.
        backup_codes: Ordered backup queue (N+1, N+2, ...) for buy-blocked rollover.
    """
    df = elig.sort_values(["alpha_score", "code"], ascending=[False, True], kind="mergesort").copy()
    df["global_rank"] = np.arange(1, len(df) + 1)

    # Assign market-cap strata (1 = smallest, n_tiers = largest)
    if n_tiers > 1 and len(df) >= n_tiers * 2:
        df["mv_tier"] = pd.qcut(
            df["log_mv"].rank(method="first"), q=n_tiers, labels=False
        ).astype(int)
    else:
        df["mv_tier"] = 0
        n_tiers = 1

    # Quota per size tier summing exactly to n_target
    base_q = n_target // n_tiers
    rem = n_target - base_q * n_tiers
    tier_quotas = {t: base_q + (1 if t < rem else 0) for t in range(n_tiers)}

    # Per-industry maximum count based on relative cap
    max_ind_cnt = {
        ind: max(1, int(np.floor(cap * n_target + 1e-9)))
        for ind, cap in ind_caps.items()
    }
    default_max_cnt = max(1, int(np.floor(0.20 * n_target + 1e-9)))

    selected: List[str] = []
    selected_set = set()
    ind_cnt: Dict[str, int] = {}
    tier_cnt: Dict[int, int] = {t: 0 for t in range(n_tiers)}

    def _can_add(ind: str) -> bool:
        return ind_cnt.get(ind, 0) < max_ind_cnt.get(ind, default_max_cnt)

    # Pass 1: Keep existing holdings within tier buffer rank (buffer_mult * tier_quota)
    held_set = {c for c, w in prev_holdings.items() if w > 1e-8}
    if held_set:
        for t in range(n_tiers):
            t_df = df[df["mv_tier"] == t].sort_values(
                ["alpha_score", "code"], ascending=[False, True], kind="mergesort"
            )
            t_buf = int(round(tier_quotas[t] * buffer_mult))
            t_top = t_df.iloc[:t_buf]
            for _, row in t_top.iterrows():
                if tier_cnt[t] >= tier_quotas[t]:
                    break
                c = str(row["code"])
                ind = str(row["citics_l1"])
                if c in held_set and c not in selected_set and _can_add(ind):
                    selected.append(c)
                    selected_set.add(c)
                    tier_cnt[t] += 1
                    ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    # Pass 2: Fill remaining slots inside each size tier by highest alpha_score
    for t in range(n_tiers):
        t_df = df[df["mv_tier"] == t].sort_values(
            ["alpha_score", "code"], ascending=[False, True], kind="mergesort"
        )
        for _, row in t_df.iterrows():
            if tier_cnt[t] >= tier_quotas[t]:
                break
            c = str(row["code"])
            ind = str(row["citics_l1"])
            if c not in selected_set and _can_add(ind):
                selected.append(c)
                selected_set.add(c)
                tier_cnt[t] += 1
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    # Pass 3: If industry cap left any tier short, fill globally by alpha_score
    if len(selected) < n_target:
        for _, row in df.iterrows():
            if len(selected) >= n_target:
                break
            c = str(row["code"])
            ind = str(row["citics_l1"])
            if c not in selected_set and _can_add(ind):
                selected.append(c)
                selected_set.add(c)
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    # Backup queue (all remaining eligible stocks ordered by alpha_score)
    backups = [str(c) for c in df["code"].tolist() if str(c) not in selected_set]
    return selected, backups


def _apply_drift_mode(
    target_w: Dict[str, float],
    prev_w: Dict[str, float],
    drift_mode: str,
) -> Dict[str, float]:
    """Adjust retained-holding weights according to drift rebalance mode.

    - 'full_rebalance': rebalance all selected stocks back to exact target_w.
    - 'no_touch': keep retained holdings at their drifted weight prev_w, allocate remaining
      capital proportionally across new entries (re-normalized to sum=1).
    - 'band_30pct': keep retained holdings if within +-30% of target_w; otherwise rebalance.
    """
    if drift_mode == "full_rebalance" or not prev_w or not target_w:
        return target_w

    kept_fixed: Dict[str, float] = {}
    to_adjust: Dict[str, float] = {}

    for c, tw in target_w.items():
        pw = prev_w.get(c, 0.0)
        if pw > 1e-8:
            if drift_mode == "no_touch":
                kept_fixed[c] = pw
            elif drift_mode == "band_30pct":
                if abs(pw - tw) <= 0.30 * tw:
                    kept_fixed[c] = pw
                else:
                    to_adjust[c] = tw
            else:
                to_adjust[c] = tw
        else:
            to_adjust[c] = tw

    fixed_sum = sum(kept_fixed.values())
    if fixed_sum >= 0.999 or not to_adjust:
        # Normalize everything safely to 1.0
        merged = {**kept_fixed, **to_adjust}
        tot = sum(merged.values())
        return {c: w / tot for c, w in merged.items()} if tot > 0 else target_w

    rem = 1.0 - fixed_sum
    adj_sum = sum(to_adjust.values())
    out = dict(kept_fixed)
    for c, tw in to_adjust.items():
        out[c] = rem * (tw / adj_sum)
    return out


def build_l4_stratified_ew(
    scored_day: pd.DataFrame,
    prev_weights: Optional[Dict[str, float]] = None,
    bench_ind_weights: Optional[Dict[str, float]] = None,
    n_target: int = DEFAULT_CONFIG.portfolio.default_n,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    drift_mode: Optional[str] = None,
    apply_hard_filter: bool = True,
) -> Tuple[Dict[str, float], List[str]]:
    """L4 Mainline: Size-Stratified Constrained Equal-Weight (zero optimizer)."""
    elig = scored_day.dropna(subset=["alpha_score"]).copy()
    if apply_hard_filter and "pass_hard_filter" in elig.columns:
        elig = elig[elig["pass_hard_filter"]]
    if elig.empty:
        return {}, []

    eff_n = min(n_target, len(elig))
    ind_caps = _build_relative_ind_caps(elig, bench_ind_weights, cfg)
    prev_w = prev_weights or {}

    selected, backups = _select_stratified_names(
        elig=elig,
        prev_holdings=prev_w,
        n_target=eff_n,
        n_tiers=cfg.portfolio.size_tiers,
        buffer_mult=cfg.portfolio.buffer_mult,
        ind_caps=ind_caps,
    )
    if not selected:
        return {}, []

    w_eq = 1.0 / len(selected)
    target = {c: w_eq for c in selected}
    d_mode = drift_mode or cfg.portfolio.default_drift_mode
    target = _apply_drift_mode(target, prev_w, d_mode)
    return target, backups


def build_l4_score_tilt(
    scored_day: pd.DataFrame,
    prev_weights: Optional[Dict[str, float]] = None,
    bench_ind_weights: Optional[Dict[str, float]] = None,
    n_target: int = DEFAULT_CONFIG.portfolio.default_n,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    drift_mode: Optional[str] = None,
    apply_hard_filter: bool = True,
) -> Tuple[Dict[str, float], List[str]]:
    """L4 Benchmark 1: Alpha Score-Tilt (gentle linear tilt ~[0.6x, 1.4x] around equal weight)."""
    elig = scored_day.dropna(subset=["alpha_score"]).copy()
    if apply_hard_filter and "pass_hard_filter" in elig.columns:
        elig = elig[elig["pass_hard_filter"]]
    if elig.empty:
        return {}, []

    eff_n = min(n_target, len(elig))
    ind_caps = _build_relative_ind_caps(elig, bench_ind_weights, cfg)
    prev_w = prev_weights or {}

    selected, backups = _select_stratified_names(
        elig=elig,
        prev_holdings=prev_w,
        n_target=eff_n,
        n_tiers=cfg.portfolio.size_tiers,
        buffer_mult=cfg.portfolio.buffer_mult,
        ind_caps=ind_caps,
    )
    if not selected:
        return {}, []

    sub = elig.set_index("code").loc[selected]
    scores = sub["alpha_score"].to_numpy(dtype=np.float64)
    # Map selected ranks smoothly to [-1, +1] so weights lie strictly in [1-s, 1+s] / N
    if len(scores) > 1:
        rk = pd.Series(scores).rank(method="average").to_numpy(dtype=np.float64)
        u = 2.0 * (rk - 1.0) / (len(scores) - 1.0) - 1.0
    else:
        u = np.zeros_like(scores)
    strength = cfg.portfolio.score_tilt_strength
    raw_w = 1.0 + strength * u
    raw_w = np.clip(raw_w, 0.5, 1.5)
    raw_w = raw_w / raw_w.sum()

    target = {c: float(w) for c, w in zip(selected, raw_w)}
    d_mode = drift_mode or cfg.portfolio.default_drift_mode
    target = _apply_drift_mode(target, prev_w, d_mode)
    return target, backups


def build_l4_lightweight_lp(
    scored_day: pd.DataFrame,
    prev_weights: Optional[Dict[str, float]] = None,
    bench_ind_weights: Optional[Dict[str, float]] = None,
    bench_log_mv_mean: Optional[float] = None,
    bench_log_mv_std: Optional[float] = None,
    n_target: int = DEFAULT_CONFIG.portfolio.default_n,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    apply_hard_filter: bool = True,
) -> Tuple[Dict[str, float], List[str]]:
    """L4 Benchmark 2: Covariance-Free Lightweight LP Optimizer (HiGHS).

    Solves linear program (NO covariance matrix):
        maximize   alpha^T w - gamma * sum_i (buy_i + sell_i)
        subject to sum_i w_i = 1
                   0 <= w_i <= w_max  (w_max = max(lp_w_max, 1.5 / n_target))
                   buy_i - sell_i = w_i - w_prev_i, buy_i >= 0, sell_i >= 0
                   |ind_w_k - bench_ind_w_k| <= lp_ind_tol
                   |w^T log_mv - bench_log_mv_mean| <= lp_mv_tol_sigma * bench_log_mv_std

    Falls back deterministically to Size-Stratified Constrained EW if infeasible.
    """
    elig = scored_day.dropna(subset=["alpha_score"]).copy()
    if apply_hard_filter and "pass_hard_filter" in elig.columns:
        elig = elig[elig["pass_hard_filter"]]
    if len(elig) < 15:
        return build_l4_stratified_ew(
            scored_day, prev_weights, bench_ind_weights, n_target=n_target, cfg=cfg,
            apply_hard_filter=apply_hard_filter,
        )

    elig = elig.sort_values(["alpha_score", "code"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    m = len(elig)
    codes = elig["code"].tolist()
    alpha = elig["alpha_score"].to_numpy(dtype=np.float64)
    # Standardize alpha cross-sectionally so gamma_to has stable scale
    a_std = float(np.std(alpha, ddof=1))
    if a_std > 1e-12:
        alpha = (alpha - float(np.mean(alpha))) / a_std

    prev_w = prev_weights or {}
    w0 = np.array([prev_w.get(c, 0.0) for c in codes], dtype=np.float64)

    p = cfg.portfolio
    w_max = max(p.lp_w_max, 1.6 / max(n_target, 1))
    if w_max * m < 1.05:
        w_max = 1.15 / m

    # Decision variables: [w (m), buy (m), sell (m)] -> 3m vars
    # Minimize: -alpha^T w + gamma * (1^T buy + 1^T sell)
    # Convert gamma_to (turnover penalty in bps/unit) relative to standardized alpha
    gamma = p.lp_gamma_to * 100.0  # 0.0025 * 100 = 0.25 std-alpha per unit one-way turnover
    c_obj = np.concatenate([-alpha, np.full(m, gamma), np.full(m, gamma)])

    # Equality constraints:
    # 1) sum(w) = 1
    # 2) w_i - buy_i + sell_i = w0_i  for i = 0..m-1
    a_eq = np.zeros((1 + m, 3 * m), dtype=np.float64)
    b_eq = np.zeros(1 + m, dtype=np.float64)
    a_eq[0, :m] = 1.0
    b_eq[0] = 1.0
    idx = np.arange(m)
    a_eq[1 + idx, idx] = 1.0
    a_eq[1 + idx, m + idx] = -1.0
    a_eq[1 + idx, 2 * m + idx] = 1.0
    b_eq[1:] = w0

    # Inequality constraints (A_ub x <= b_ub): industry deviation & mean log_mv deviation
    ub_rows: List[np.ndarray] = []
    ub_rhs: List[float] = []

    if bench_ind_weights is not None:
        inds = elig["citics_l1"].to_numpy()
        uniq_inds = sorted(set(inds) | set(bench_ind_weights.keys()))
        for ind in uniq_inds:
            mask = (inds == ind).astype(np.float64)
            bw = float(bench_ind_weights.get(ind, 0.0))
            if mask.sum() == 0:
                continue
            hi = min(bw + p.lp_ind_tol, p.ind_abs_cap)
            lo = max(0.0, bw - p.lp_ind_tol)
            # Only impose upper cap strictly; lower bound only if enough names exist
            row_hi = np.zeros(3 * m, dtype=np.float64)
            row_hi[:m] = mask
            ub_rows.append(row_hi)
            ub_rhs.append(hi)
            if lo > 0.0 and mask.sum() * w_max >= lo + 1e-4:
                row_lo = np.zeros(3 * m, dtype=np.float64)
                row_lo[:m] = -mask
                ub_rows.append(row_lo)
                ub_rhs.append(-lo)

    if bench_log_mv_mean is not None and bench_log_mv_std is not None and bench_log_mv_std > 1e-8:
        lmv = elig["log_mv"].to_numpy(dtype=np.float64)
        tol = p.lp_mv_tol_sigma * bench_log_mv_std
        r_hi = np.zeros(3 * m, dtype=np.float64)
        r_hi[:m] = lmv
        ub_rows.append(r_hi)
        ub_rhs.append(bench_log_mv_mean + tol)
        r_lo = np.zeros(3 * m, dtype=np.float64)
        r_lo[:m] = -lmv
        ub_rows.append(r_lo)
        ub_rhs.append(-(bench_log_mv_mean - tol))

    a_ub = np.vstack(ub_rows) if ub_rows else None
    b_ub = np.array(ub_rhs, dtype=np.float64) if ub_rhs else None

    bounds = [(0.0, w_max)] * m + [(0.0, None)] * (2 * m)
    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success or res.x is None:
        return build_l4_stratified_ew(
            scored_day, prev_weights, bench_ind_weights, n_target=n_target, cfg=cfg,
            apply_hard_filter=apply_hard_filter,
        )

    w_sol = np.clip(res.x[:m], 0.0, w_max)
    # Clean numerical dust (< 1e-4) and re-normalize
    w_sol = np.where(w_sol >= 1e-4, w_sol, 0.0)
    tot = float(w_sol.sum())
    if tot <= 1e-6:
        return build_l4_stratified_ew(
            scored_day, prev_weights, bench_ind_weights, n_target=n_target, cfg=cfg,
            apply_hard_filter=apply_hard_filter,
        )
    w_sol = w_sol / tot
    target = {c: float(w) for c, w in zip(codes, w_sol) if w > 0.0}
    backups = [c for c in codes if c not in target]
    return target, backups


def _build_relative_ind_caps(
    elig: pd.DataFrame,
    bench_ind_weights: Optional[Dict[str, float]],
    cfg: ProjectConfig,
) -> Dict[str, float]:
    """Compute relative industry cap: min(bench_w + ind_rel_cap, ind_abs_cap)."""
    if bench_ind_weights is None:
        counts = elig["citics_l1"].value_counts(normalize=True).to_dict()
    else:
        counts = bench_ind_weights
    all_inds = set(elig["citics_l1"].unique()) | set(counts.keys())
    return {
        str(ind): min(float(counts.get(ind, 0.0)) + cfg.portfolio.ind_rel_cap, cfg.portfolio.ind_abs_cap)
        for ind in all_inds
    }
