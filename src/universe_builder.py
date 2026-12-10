"""PIT Micro400 / Micro500 universe builder, L2 hard risk filter, and 868008.WI reconciliation."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, ProjectConfig


def classify_board(codes: pd.Series) -> pd.Series:
    """Classify Wind codes into MAIN, CHINEXT, STAR, BSE, or B_SHARE."""
    s = codes.astype(str)
    is_bj = s.str.endswith(".BJ")
    is_b = s.str.startswith("200") | s.str.startswith("900")
    is_star = s.str.startswith("688") | s.str.startswith("689")
    is_chinext = s.str.startswith("300") | s.str.startswith("301")
    return pd.Series(
        np.select(
            [is_bj, is_b, is_star, is_chinext],
            ["BSE", "B_SHARE", "STAR", "CHINEXT"],
            default="MAIN",
        ),
        index=codes.index,
    )


def build_base_universe(
    daily_df: pd.DataFrame,
    pool_size: int = 400,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    include_suspended_for_recon: bool = False,
) -> pd.DataFrame:
    """Build strictly PIT Micro-N base universe (L1) ranked ascending by total_mv (S_VAL_MV).

    Eligibility rules (all observed on date T):
    - Shanghai / Shenzhen A-shares (excludes .BJ, B-shares 200xxx/900xxx)
    - Non-ST (is_st == 0) and not delisted
    - Listed >= min_list_calendar_days (~60 trading days)
    - total_mv > 0
    - trade_status != '停牌' (unless include_suspended_for_recon=True for index constituent recon)
    """
    df = daily_df.copy()
    board = classify_board(df["code"])
    df["board"] = board

    elig = (
        board.isin(["MAIN", "CHINEXT", "STAR"])
        & (df["is_st"] == 0)
        & (df["total_mv"] > 0)
        & (df["days_listed"] >= cfg.universe.min_list_calendar_days)
    )
    if not include_suspended_for_recon:
        elig = elig & (df["trade_status"] != "停牌")

    # Exclude already-delisted rows if delist_date is populated and <= date
    if "delist_date" in df.columns:
        delist_dt = pd.to_datetime(df["delist_date"], format="%Y%m%d", errors="coerce")
        elig = elig & (delist_dt.isna() | (delist_dt > df["date"]))

    sub = df.loc[elig].copy()
    sub = sub.sort_values(["date", "total_mv", "code"], kind="mergesort")
    sub["mv_rank"] = sub.groupby("date", sort=False).cumcount() + 1
    univ = sub[sub["mv_rank"] <= pool_size].copy()
    univ["log_mv"] = np.log(univ["total_mv"].clip(lower=1.0))
    univ["pool_size"] = pool_size
    return univ.reset_index(drop=True)


def apply_hard_risk_filter(
    univ_df: pd.DataFrame,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    enable_financial_rule: bool = True,
) -> pd.DataFrame:
    """Apply strictly PIT L2 hard risk exclusion rules (board-aware and regime-aware).

    Rules:
    1. Anti-face-value delisting: close >= 1.5 RMB.
    2. Anti-negative equity: net_assets > 0 (when reported).
    3. Liquidity floor: adv_20 >= 10M RMB.
    4. Board-aware & regime-aware statutory financial delisting warning (PIT):
       - On/after 2024-04-30 (New Nine Articles):
           * MAIN board: exclude if oper_rev_ttm < 300M AND net_profit_ttm < 0
           * STAR / CHINEXT: exclude if oper_rev_ttm < 100M AND net_profit_ttm < 0
       - Before 2024-04-30:
           * Historical uniform threshold: exclude if oper_rev_ttm < 100M AND net_profit_ttm < 0
    """
    df = univ_df.copy()
    if "board" not in df.columns:
        df["board"] = classify_board(df["code"])

    u = cfg.universe
    pass_price = df["close"] >= u.min_close_price
    pass_liq = df["adv_20"].isna() | (df["adv_20"] >= u.min_adv_20d)
    if u.require_positive_net_assets and "net_assets" in df.columns:
        pass_equity = df["net_assets"].isna() | (df["net_assets"] > 0.0)
    else:
        pass_equity = pd.Series(True, index=df.index)

    if enable_financial_rule and {"oper_rev_ttm", "net_profit_ttm"}.issubset(df.columns):
        post_new_nine = df["date"] >= pd.Timestamp(cfg.dates.new_nine_articles_date)
        rev_floor = np.where(
            post_new_nine & (df["board"] == "MAIN"),
            u.main_board_rev_floor_post_2024,
            np.where(
                post_new_nine,
                u.star_chinext_rev_floor_post_2024,
                u.hist_rev_floor_pre_2024,
            ),
        )
        fin_warn = (
            df["oper_rev_ttm"].notna()
            & df["net_profit_ttm"].notna()
            & (df["oper_rev_ttm"] < rev_floor)
            & (df["net_profit_ttm"] < 0.0)
        )
        pass_fin = ~fin_warn
    else:
        pass_fin = pd.Series(True, index=df.index)

    df["pass_price"] = pass_price
    df["pass_liq"] = pass_liq
    df["pass_equity"] = pass_equity
    df["pass_fin"] = pass_fin
    df["pass_hard_filter"] = pass_price & pass_liq & pass_equity & pass_fin
    return df


def reconcile_with_868008(
    daily_df: pd.DataFrame,
    index_df: pd.DataFrame,
    const_df: pd.DataFrame,
    start_date: str = DEFAULT_CONFIG.dates.is_start,
    end_date: str = DEFAULT_CONFIG.dates.oos1_end,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> Dict[str, float]:
    """Reconcile reconstructed Bottom-400 daily equal-weight return & constituents against 868008.WI.

    Checks:
    1. Daily return correlation between PIT Bottom-400 (rebalanced daily at T-1 close) and 868008.WI
       over the 2017-2024 daily-rebalance regime (target > 0.995).
    2. Monthly constituent overlap rate against wind_api.index_constituents snapshots.
    """
    sub = daily_df[
        (daily_df["date"] >= pd.Timestamp(start_date))
        & (daily_df["date"] <= pd.Timestamp(end_date))
    ].copy()
    univ_recon = build_base_universe(
        sub, pool_size=400, cfg=cfg, include_suspended_for_recon=True
    )

    # Constituent overlap on snapshot dates
    overlaps = []
    if const_df is not None and not const_df.empty:
        c_sub = const_df[
            (const_df["date"] >= pd.Timestamp(start_date))
            & (const_df["date"] <= pd.Timestamp(end_date))
        ]
        u_by_date = univ_recon.groupby("date")["code"].apply(set).to_dict()
        for dt, grp in c_sub.groupby("date"):
            if dt in u_by_date:
                official = set(grp["code"])
                recon = u_by_date[dt]
                if official:
                    overlaps.append(len(official & recon) / len(official))

    # Reconstruct daily-rebalanced Bottom-400 return: pick Bottom-400 at T-1, earn ret_close at T
    dates = sorted(sub["date"].unique())
    date_next = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    prev_pool = univ_recon[["date", "code"]].copy()
    prev_pool["next_date"] = prev_pool["date"].map(date_next)
    prev_pool = prev_pool.dropna(subset=["next_date"])

    ret_panel = sub[["date", "code", "ret_close"]].rename(columns={"date": "next_date"})
    joined = prev_pool.merge(ret_panel, on=["next_date", "code"], how="left")
    recon_ret = joined.groupby("next_date")["ret_close"].mean().rename("recon_ret")

    idx = index_df.set_index("date")["ret"].rename("idx_ret")
    aligned = pd.concat([recon_ret, idx], axis=1).dropna()
    corr = float(aligned["recon_ret"].corr(aligned["idx_ret"])) if len(aligned) > 10 else np.nan
    mae_bps = float((aligned["recon_ret"] - aligned["idx_ret"]).abs().mean() * 1e4) if len(aligned) > 10 else np.nan
    ann_diff = float((aligned["recon_ret"] - aligned["idx_ret"]).mean() * 242.0) if len(aligned) > 10 else np.nan

    return {
        "n_aligned_days": int(len(aligned)),
        "daily_ret_corr": corr,
        "daily_mae_bps": mae_bps,
        "ann_ret_diff": ann_diff,
        "constituent_overlap_mean": float(np.mean(overlaps)) if overlaps else np.nan,
        "constituent_overlap_min": float(np.min(overlaps)) if overlaps else np.nan,
        "n_snapshot_dates": int(len(overlaps)),
    }


def compute_benchmark_industry_and_size(univ_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return daily equal-weight CITICS L1 industry weights and log_mv mean/std for a universe."""
    counts = univ_df.groupby(["date", "citics_l1"]).size().rename("cnt")
    totals = univ_df.groupby("date").size().rename("tot")
    ind_w = (counts / totals).unstack(fill_value=0.0)
    mv_stats = univ_df.groupby("date")["log_mv"].agg(["mean", "std"]).rename(
        columns={"mean": "log_mv_mean", "std": "log_mv_std"}
    )
    return ind_w, mv_stats
