"""Strictly causal cross-sectional factor preprocessing and minimal multi-factor composition.

Key invariants:
- Every date T cross-section is processed exclusively with date-T values inside the
  active micro-cap pool -> guarantees truncation invariance (< 1e-12).
- Rolling ICIR weights use strictly lagged realized labels <= T - (H + 1) trading days.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import DEFAULT_CONFIG, ProjectConfig, get_factor_spec_map


def _mad_winsorize(vals: np.ndarray, n_mad: float = 3.0) -> np.ndarray:
    """Cross-sectional 3 * MAD winsorization (only uses current date's finite observations)."""
    out = vals.astype(np.float64, copy=True)
    valid = np.isfinite(out)
    if valid.sum() < 5:
        return out
    med = float(np.median(out[valid]))
    mad = float(np.median(np.abs(out[valid] - med)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        return out
    lo = med - n_mad * scale
    hi = med + n_mad * scale
    out[valid] = np.clip(out[valid], lo, hi)
    return out


def _rank_gauss(vals: np.ndarray) -> np.ndarray:
    """Cross-sectional Rank-Gauss Z = Phi^{-1}((rank - 0.5) / N)."""
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(vals)
    n = int(valid.sum())
    if n < 3:
        return out
    ranks = pd.Series(vals[valid]).rank(method="average").to_numpy(dtype=np.float64)
    u = np.clip((ranks - 0.5) / float(n), 1e-6, 1.0 - 1e-6)
    out[valid] = norm.ppf(u)
    return out


def _ols_size_neutralize(vals: np.ndarray, log_mv: np.ndarray) -> np.ndarray:
    """Regress cross-sectional factor values on [1, log_mv] and return standardized residual."""
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(vals) & np.isfinite(log_mv)
    if valid.sum() < 10:
        return out
    x = log_mv[valid]
    y = vals[valid]
    xm = x.mean()
    ym = y.mean()
    denom = float(np.sum((x - xm) ** 2))
    if denom <= 1e-12:
        res = y - ym
    else:
        beta = float(np.sum((x - xm) * (y - ym)) / denom)
        res = y - (ym + beta * (x - xm))
    sd = float(np.std(res, ddof=1))
    out[valid] = res / sd if sd > 1e-12 else res
    return out


def preprocess_factors_cross_section(
    univ_df: pd.DataFrame,
    factor_panel: pd.DataFrame,
    factors: Sequence[str],
    directions: Dict[str, int],
    size_neutralize: bool = False,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Preprocess selected factors strictly date-by-date inside the active universe.

    Steps per date T:
      1. Multiply by IS-frozen direction (+1 / -1)
      2. Cross-sectional 3 * MAD winsorization
      3. Optional intra-pool log(MV) OLS neutralization
      4. Cross-sectional Rank-Gauss transformation
      5. Require stock valid-factor coverage >= min_stock_factor_ratio (80%),
         fill remaining missing factor values with cross-sectional median 0.0.
    """
    keep_cols = ["date", "code", "log_mv"]
    extra_cols = [c for c in ("citics_l1", "total_mv", "pass_hard_filter") if c in univ_df.columns]
    df = univ_df[keep_cols + extra_cols].merge(
        factor_panel[["date", "code"] + list(factors)],
        on=["date", "code"],
        how="left",
    )

    z_cols = [f"z_{f}" for f in factors]
    n_fac = len(factors)
    min_valid = int(np.ceil(cfg.selection.min_stock_factor_ratio * n_fac))

    out_frames: List[pd.DataFrame] = []
    for _, grp in df.groupby("date", sort=True):
        g = grp.copy()
        lmv = g["log_mv"].to_numpy(dtype=np.float64)
        valid_counts = np.zeros(len(g), dtype=np.int32)

        for f, zc in zip(factors, z_cols):
            raw = g[f].to_numpy(dtype=np.float64) * float(directions[f])
            win = _mad_winsorize(raw, n_mad=cfg.selection.mad_n)
            if size_neutralize:
                win = _ols_size_neutralize(win, lmv)
            z = _rank_gauss(win)
            valid_counts += np.isfinite(z).astype(np.int32)
            # Fill missing with cross-sectional median 0.0 (after validity tracking)
            g[zc] = np.where(np.isfinite(z), z, 0.0)

        g["valid_factor_cnt"] = valid_counts
        g["pass_factor_cov"] = valid_counts >= min_valid
        # Also attach negative log_mv Rank-Gauss for optional Version-B explicit size anchor
        g["z_neg_size"] = _rank_gauss(-lmv)
        g["z_neg_size"] = g["z_neg_size"].fillna(0.0)
        out_frames.append(g)

    res = pd.concat(out_frames, ignore_index=True)
    return res


def compute_composite_scores(
    z_df: pd.DataFrame,
    factors: Sequence[str],
    tail_factors: Optional[Sequence[str]] = None,
    method: str = "EW_RANK",
    size_anchor_weight: float = 0.0,
    daily_df: Optional[pd.DataFrame] = None,
    horizon: int = 10,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Compute composite Alpha score (L4) and Tail-Exclusion score (L3).

    Supported methods:
      - 'EW_RANK'  : Zero-parameter equal weight across selected factors (Primary)
      - 'CAT_EW'   : Equal weight within economic cluster, then equal weight across clusters
      - 'ROLL_ICIR': Strictly causal rolling historical positive ICIR with H+1 embargo,
                     single-factor weights clipped to [0.05, 0.30]
    """
    df = z_df.copy()
    z_cols = [f"z_{f}" for f in factors]
    spec_map = get_factor_spec_map()

    if method == "EW_RANK":
        weights = {f: 1.0 / len(factors) for f in factors}
        alpha_raw = sum(df[f"z_{f}"] * weights[f] for f in factors)
    elif method == "CAT_EW":
        clusters: Dict[str, List[str]] = {}
        for f in factors:
            cl = spec_map[f].cluster if f in spec_map else "other"
            clusters.setdefault(cl, []).append(f)
        n_cl = len(clusters)
        weights = {}
        for cl, flist in clusters.items():
            for f in flist:
                weights[f] = (1.0 / n_cl) / len(flist)
        alpha_raw = sum(df[f"z_{f}"] * weights[f] for f in factors)
    elif method == "ROLL_ICIR":
        if daily_df is None:
            raise ValueError("daily_df is required for ROLL_ICIR composite.")
        w_by_date = _compute_causal_rolling_icir_weights(
            df, daily_df, factors, horizon=horizon, cfg=cfg
        )
        w_aligned = df[["date"]].merge(w_by_date, on="date", how="left")
        alpha_raw = np.zeros(len(df), dtype=np.float64)
        for f in factors:
            wf = w_aligned[f"w_{f}"].fillna(1.0 / len(factors)).to_numpy(dtype=np.float64)
            alpha_raw += df[f"z_{f}"].to_numpy(dtype=np.float64) * wf
        alpha_raw = pd.Series(alpha_raw, index=df.index)
    else:
        raise ValueError(f"Unknown composite method: {method}")

    if size_anchor_weight > 0.0:
        alpha_raw = (1.0 - size_anchor_weight) * alpha_raw + size_anchor_weight * df["z_neg_size"]

    df["alpha_score"] = alpha_raw.astype(np.float64)

    # Tail-exclusion score (L3): average of tail-exclusion factors present in selected pool
    # (falls back to full alpha_score if none specified)
    t_list = [f for f in (tail_factors or []) if f"z_{f}" in df.columns]
    if t_list:
        df["tail_score"] = sum(df[f"z_{f}"] for f in t_list) / float(len(t_list))
    else:
        df["tail_score"] = df["alpha_score"]

    # Mask stocks failing stock-level factor coverage gate (>= 80%)
    df.loc[~df["pass_factor_cov"], ["alpha_score", "tail_score"]] = np.nan
    return df


def _compute_causal_rolling_icir_weights(
    z_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    factors: Sequence[str],
    horizon: int,
    cfg: ProjectConfig,
) -> pd.DataFrame:
    """Estimate rolling positive ICIR weights at date T using strictly dates <= T - (H + 1).

    Zero look-ahead guarantee: a forward H-day return starting at T_0 + 1 ends at T_0 + 1 + H.
    Therefore on date T, only labels from dates with index <= idx(T) - (H + 1) are realized!
    """
    from src.factor_audit import compute_forward_vwap_returns

    fwd = compute_forward_vwap_returns(daily_df, horizons=(horizon,))
    ret_col = f"fwd_vwap_{horizon}d"
    panel = z_df[["date", "code"] + [f"z_{f}" for f in factors]].merge(
        fwd[["date", "code", ret_col]], on=["date", "code"], how="left"
    )

    dates = sorted(panel["date"].unique())
    # Realized daily cross-sectional RankIC for each date
    ic_rows = []
    for dt, grp in panel.groupby("date", sort=True):
        r = grp[ret_col].to_numpy(dtype=np.float64)
        valid_r = np.isfinite(r)
        row = {"date": dt}
        if valid_r.sum() < 30:
            for f in factors:
                row[f] = np.nan
        else:
            r_rk = pd.Series(r[valid_r]).rank().to_numpy(dtype=np.float64)
            for f in factors:
                zv = grp[f"z_{f}"].to_numpy(dtype=np.float64)[valid_r]
                row[f] = float(np.corrcoef(zv, r_rk)[0, 1]) if np.std(zv) > 1e-12 else 0.0
        ic_rows.append(row)

    ic_df = pd.DataFrame(ic_rows).set_index("date").sort_index()

    # Shift strictly by (horizon + 1) trading days so date T only sees fully realized labels
    embargo_shift = horizon + 1
    win = cfg.selection.roll_icir_window
    w_min = cfg.selection.roll_icir_min_weight
    w_max = cfg.selection.roll_icir_max_weight

    shifted = ic_df.shift(embargo_shift)
    roll_mean = shifted.rolling(win, min_periods=20).mean()
    roll_std = shifted.rolling(win, min_periods=20).std(ddof=1).replace(0.0, np.nan)
    roll_icir = (roll_mean / roll_std).clip(lower=0.0)

    out_rows = []
    eq = 1.0 / len(factors)
    for dt in dates:
        if dt not in roll_icir.index:
            w = np.full(len(factors), eq)
        else:
            vals = roll_icir.loc[dt, list(factors)].to_numpy(dtype=np.float64)
            if not np.isfinite(vals).any() or np.nansum(vals) <= 1e-12:
                w = np.full(len(factors), eq)
            else:
                vals = np.where(np.isfinite(vals), vals, 0.0)
                w = vals / vals.sum()
                w = np.clip(w, w_min, w_max)
                w = w / w.sum()
        rec = {"date": dt}
        for f, wf in zip(factors, w):
            rec[f"w_{f}"] = float(wf)
        out_rows.append(rec)

    return pd.DataFrame(out_rows)
