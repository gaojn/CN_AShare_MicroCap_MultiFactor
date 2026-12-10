"""Unified ClickHouse data loader and local parquet cache manager.

Design principles:
- Zero local machine path dependencies; portable to any Linux server.
- Pulls 2016-2026 daily bars directly from wind_db.VW_ASHARE_STOCK_DAILY by year
  to avoid ex-dividend adjustment factor discontinuities from spliced caches.
- Standardizes monetary units on ingestion:
    * total_mv  -> RMB Yuan (S_VAL_MV * 1e4)
    * amount    -> RMB Yuan (S_DQ_AMOUNT * 1e3)
    * oper_rev_ttm / net_profit_ttm / net_assets -> RMB Yuan (already Yuan)
    * adj_vwap  -> S_DQ_AVGPRICE * S_DQ_ADJFACTOR
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import (
    CANDIDATE_FACTOR_SPECS,
    DATA_DIR,
    DEFAULT_CONFIG,
    FACTOR_CACHE_DIR,
    ClickHouseConfig,
    ProjectConfig,
    ensure_dirs,
)

logger = logging.getLogger(__name__)


class ClickHouseClient:
    """Thin self-contained wrapper around clickhouse_connect with retry."""

    def __init__(self, cfg: ClickHouseConfig = DEFAULT_CONFIG.ch):
        self.cfg = cfg
        self._client = None

    def connect(self):
        if self._client is not None:
            return self._client
        if not self.cfg.password:
            raise EnvironmentError(
                "CLICKHOUSE_WIND_PASSWORD is not set. Export it in your shell or .env file."
            )
        import clickhouse_connect

        self._client = clickhouse_connect.get_client(
            host=self.cfg.host,
            port=self.cfg.port,
            username=self.cfg.username,
            password=self.cfg.password,
            database=self.cfg.default_db,
            connect_timeout=self.cfg.connect_timeout,
            send_receive_timeout=self.cfg.send_receive_timeout,
        )
        return self._client

    def query_df(self, sql: str, retries: int = 3) -> pd.DataFrame:
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                client = self.connect()
                return client.query_df(sql)
            except Exception as exc:  # pragma: no cover - network path
                last_err = exc
                logger.warning("ClickHouse query failed (attempt %d/%d): %s", attempt, retries, exc)
                self._client = None
                time.sleep(min(2 * attempt, 6))
        raise RuntimeError(f"ClickHouse query failed after {retries} attempts: {last_err}") from last_err


def _normalize_daily_bars_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw VW_ASHARE_STOCK_DAILY columns to canonical names and RMB Yuan units."""
    if df.empty:
        return df
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["TRADE_DT"]).dt.normalize(),
            "code": df["S_INFO_WINDCODE"].astype(str),
            "open": pd.to_numeric(df["S_DQ_OPEN"], errors="coerce"),
            "high": pd.to_numeric(df["S_DQ_HIGH"], errors="coerce"),
            "low": pd.to_numeric(df["S_DQ_LOW"], errors="coerce"),
            "close": pd.to_numeric(df["S_DQ_CLOSE"], errors="coerce"),
            "pre_close": pd.to_numeric(df["S_DQ_PRECLOSE"], errors="coerce"),
            "vwap": pd.to_numeric(df["S_DQ_AVGPRICE"], errors="coerce"),
            "adj_factor": pd.to_numeric(df["S_DQ_ADJFACTOR"], errors="coerce"),
            "adj_open": pd.to_numeric(df["S_DQ_ADJOPEN"], errors="coerce"),
            "adj_high": pd.to_numeric(df["S_DQ_ADJHIGH"], errors="coerce"),
            "adj_low": pd.to_numeric(df["S_DQ_ADJLOW"], errors="coerce"),
            "adj_close": pd.to_numeric(df["S_DQ_ADJCLOSE"], errors="coerce"),
            "adj_pre_close": pd.to_numeric(df["S_DQ_ADJPRECLOSE"], errors="coerce"),
            "limit_up": pd.to_numeric(df["S_DQ_LIMIT"], errors="coerce"),
            "limit_down": pd.to_numeric(df["S_DQ_STOPPING"], errors="coerce"),
            "up_down_limit_status": pd.to_numeric(df["UP_DOWN_LIMIT_STATUS"], errors="coerce"),
            "trade_status": df["S_DQ_TRADESTATUS"].fillna("").astype(str),
            # Verified ClickHouse units: S_VAL_MV in 万元 (*1e4), S_DQ_AMOUNT in 千元 (*1e3)
            "total_mv": pd.to_numeric(df["S_VAL_MV"], errors="coerce") * 1e4,
            "float_mv": pd.to_numeric(df["S_DQ_MV"], errors="coerce") * 1e4,
            "amount": pd.to_numeric(df["S_DQ_AMOUNT"], errors="coerce") * 1e3,
            "volume": pd.to_numeric(df["S_DQ_VOLUME"], errors="coerce"),
            "turn": pd.to_numeric(df["S_DQ_TURN"], errors="coerce"),
            # Financial TTM / net equity already in RMB Yuan
            "oper_rev_ttm": pd.to_numeric(df["OPER_REV_TTM"], errors="coerce"),
            "net_profit_ttm": pd.to_numeric(df["NET_PROFIT_PARENT_COMP_TTM"], errors="coerce"),
            "net_assets": pd.to_numeric(df["NET_ASSETS_TODAY"], errors="coerce"),
            "citics_l1": df["CITICS_IND_NAME_L1"].fillna("其他").replace("", "其他").astype(str),
            "is_st": pd.to_numeric(df["IS_ST"], errors="coerce").fillna(0).astype(np.int8),
            "name": df["S_INFO_NAME"].fillna("").astype(str),
            "list_date": df["S_INFO_LISTDATE"].fillna("").astype(str),
            "delist_date": df["S_INFO_DELISTDATE"].fillna("").astype(str),
        }
    )
    # Exact forward-consistent adj_vwap using identical adj_factor as adj_close
    valid_vwap = (out["vwap"] > 0) & (out["adj_factor"] > 0)
    out["adj_vwap"] = np.where(valid_vwap, out["vwap"] * out["adj_factor"], out["adj_open"])
    # Clean daily return from adjusted close / adjusted pre-close
    out["ret_close"] = np.where(
        out["adj_pre_close"] > 0, out["adj_close"] / out["adj_pre_close"] - 1.0, np.nan
    )
    out = out.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    return out


def fetch_daily_bars_by_year(
    start_year: int = 2016,
    end_year: int = 2026,
    force: bool = False,
    ch: Optional[ClickHouseClient] = None,
) -> List[Path]:
    """Pull daily bars year-by-year from ClickHouse into data/daily_bars_{year}.parquet."""
    ensure_dirs()
    ch = ch or ClickHouseClient()
    written: List[Path] = []
    for yr in range(start_year, end_year + 1):
        out_path = DATA_DIR / f"daily_bars_{yr}.parquet"
        if out_path.exists() and not force:
            logger.info("Using cached %s", out_path.name)
            written.append(out_path)
            continue
        sql = f"""
        SELECT
            TRADE_DT, S_INFO_WINDCODE,
            S_DQ_OPEN, S_DQ_HIGH, S_DQ_LOW, S_DQ_CLOSE, S_DQ_PRECLOSE,
            S_DQ_AVGPRICE, S_DQ_ADJFACTOR,
            S_DQ_ADJOPEN, S_DQ_ADJHIGH, S_DQ_ADJLOW, S_DQ_ADJCLOSE, S_DQ_ADJPRECLOSE,
            S_DQ_LIMIT, S_DQ_STOPPING, UP_DOWN_LIMIT_STATUS, S_DQ_TRADESTATUS,
            S_VAL_MV, S_DQ_MV, S_DQ_AMOUNT, S_DQ_VOLUME, S_DQ_TURN,
            OPER_REV_TTM, NET_PROFIT_PARENT_COMP_TTM, NET_ASSETS_TODAY,
            CITICS_IND_NAME_L1, IS_ST, S_INFO_NAME, S_INFO_LISTDATE, S_INFO_DELISTDATE
        FROM wind_db.VW_ASHARE_STOCK_DAILY
        WHERE TRADE_DT >= '{yr}-01-01' AND TRADE_DT <= '{yr}-12-31'
          AND (endsWith(S_INFO_WINDCODE, '.SH') OR endsWith(S_INFO_WINDCODE, '.SZ'))
        """
        logger.info("Fetching daily bars for year %d from ClickHouse...", yr)
        raw = ch.query_df(sql)
        norm = _normalize_daily_bars_df(raw)
        norm.to_parquet(out_path, index=False)
        logger.info("Saved %s (%d rows)", out_path.name, len(norm))
        written.append(out_path)
    return written


def load_daily_bars(
    start_date: str = DEFAULT_CONFIG.dates.warmup_start,
    end_date: str = DEFAULT_CONFIG.dates.lockbox_end,
) -> pd.DataFrame:
    """Load cached yearly daily bars within [start_date, end_date]."""
    s_yr = pd.Timestamp(start_date).year
    e_yr = pd.Timestamp(end_date).year
    frames: List[pd.DataFrame] = []
    for yr in range(s_yr, e_yr + 1):
        p = DATA_DIR / f"daily_bars_{yr}.parquet"
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run with --fetch-data first to populate ClickHouse caches."
            )
        frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)
    s_ts = pd.Timestamp(start_date)
    e_ts = pd.Timestamp(end_date)
    df = df[(df["date"] >= s_ts) & (df["date"] <= e_ts)].copy()
    df = df.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    return df


def compute_causal_market_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal (<= T) rolling liquidity, volatility, and exact limit prices."""
    df = daily_df.sort_values(["code", "date"], kind="mergesort").copy()

    # Strictly causal 20d ADV (RMB) and 20d realized daily return volatility
    grp = df.groupby("code", sort=False)
    df["adv_20"] = grp["amount"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["vol_20_daily"] = grp["ret_close"].transform(lambda s: s.rolling(20, min_periods=10).std())

    # Exact calendar days listed (PIT)
    list_dt = pd.to_datetime(df["list_date"], format="%Y%m%d", errors="coerce")
    df["days_listed"] = (df["date"] - list_dt).dt.days.fillna(-1)

    # Exact fallback limit prices for ~5% historical rows (mainly 2017) where S_DQ_LIMIT is null
    is_star = df["code"].str.startswith("688")
    is_chinext = df["code"].str.startswith("300") | df["code"].str.startswith("301")
    after_reg = df["date"] >= pd.Timestamp(DEFAULT_CONFIG.dates.chinext_20pct_date)
    limit_pct = np.where(
        is_star | (is_chinext & after_reg),
        0.20,
        np.where(df["is_st"] == 1, 0.05, 0.10),
    )
    # Ex-dividend adjusted reference price when pre_close differs from prior close
    ref_close = df["pre_close"].where(df["pre_close"] > 0, df["close"])
    calc_up = np.floor(ref_close * (1.0 + limit_pct) * 100.0 + 0.5) / 100.0
    calc_dn = np.floor(ref_close * (1.0 - limit_pct) * 100.0 + 0.5) / 100.0

    df["limit_up"] = np.where(df["limit_up"] > 0, df["limit_up"], calc_up)
    df["limit_down"] = np.where(df["limit_down"] > 0, df["limit_down"], calc_dn)

    # Sort back by (date, code) for cross-sectional speed
    df = df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    return df


def fetch_index_868008(
    start_date: str = "2015-01-01",
    end_date: str = DEFAULT_CONFIG.dates.lockbox_end,
    force: bool = False,
    ch: Optional[ClickHouseClient] = None,
) -> pd.DataFrame:
    """Pull official 868008.WI total return index daily bars."""
    ensure_dirs()
    out_path = DATA_DIR / "index_868008.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)
    ch = ch or ClickHouseClient()
    sql = f"""
    SELECT trade_date AS date, open, high, low, close, pre_close, pct_chg, volume, amount
    FROM wind_api.index_daily_bars
    WHERE wind_code = '{DEFAULT_CONFIG.benchmark_code}'
      AND trade_date >= '{start_date}' AND trade_date <= '{end_date}'
    ORDER BY trade_date
    """
    df = ch.query_df(sql)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["ret"] = np.where(df["pre_close"] > 0, df["close"] / df["pre_close"] - 1.0, df["pct_chg"] / 100.0)
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved %s (%d rows)", out_path.name, len(df))
    return df


def fetch_index_constituents_868008(
    force: bool = False,
    ch: Optional[ClickHouseClient] = None,
) -> pd.DataFrame:
    """Pull official monthly 868008.WI constituent snapshots."""
    ensure_dirs()
    out_path = DATA_DIR / "constituents_868008.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)
    ch = ch or ClickHouseClient()
    sql = f"""
    SELECT asof_date AS date, wind_code AS code, sec_name, i_weight, industry
    FROM wind_api.index_constituents
    WHERE index_code = '{DEFAULT_CONFIG.benchmark_code}'
      AND asof_date >= '2016-01-01'
    ORDER BY asof_date, wind_code
    """
    df = ch.query_df(sql)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str)
    df = df.drop_duplicates(subset=["date", "code"], keep="last").reset_index(drop=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved %s (%d rows)", out_path.name, len(df))
    return df


def fetch_factor_defs(
    force: bool = False,
    ch: Optional[ClickHouseClient] = None,
) -> pd.DataFrame:
    """Pull metadata for all PROD/REVIEW factors from the_quant.factor_defs."""
    ensure_dirs()
    out_path = DATA_DIR / "factor_defs.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)
    ch = ch or ClickHouseClient()
    sql = """
    SELECT code AS factor, status, category_l1, category_l2, direction,
           name, description, value_start_date, value_end_date
    FROM the_quant.factor_defs FINAL
    WHERE status IN ('PROD', 'REVIEW')
    ORDER BY code
    """
    df = ch.query_df(sql)
    df.to_parquet(out_path, index=False)
    return df


def fetch_factors(
    factors: Optional[Sequence[str]] = None,
    start_date: str = DEFAULT_CONFIG.dates.warmup_start,
    end_date: str = DEFAULT_CONFIG.dates.lockbox_end,
    force: bool = False,
    ch: Optional[ClickHouseClient] = None,
    micro_mv_rank_cap: Optional[int] = 650,
) -> List[Path]:
    """Pull per-factor daily panels from the_quant.factor_values_daily into data/factors/{f}.parquet.

    Leverages primary sorting key (factor, date, code). When `micro_mv_rank_cap` is set
    (default 650, safely supersetting Micro400 and Micro500), filters server-side to
    daily bottom-K eligible A-shares (~8x faster network transfer & smaller cache).
    """
    ensure_dirs()
    ch = ch or ClickHouseClient()
    factor_list = list(factors) if factors is not None else [s.code for s in CANDIDATE_FACTOR_SPECS]
    written: List[Path] = []
    for idx, fcode in enumerate(factor_list, 1):
        out_path = FACTOR_CACHE_DIR / f"{fcode}.parquet"
        if out_path.exists() and not force:
            written.append(out_path)
            continue
        if micro_mv_rank_cap is not None and micro_mv_rank_cap > 0:
            sql = f"""
            WITH micro AS (
                SELECT TRADE_DT AS date, S_INFO_WINDCODE AS code
                FROM (
                    SELECT TRADE_DT, S_INFO_WINDCODE,
                           row_number() OVER (PARTITION BY TRADE_DT ORDER BY S_VAL_MV ASC) AS rnk
                    FROM wind_db.VW_ASHARE_STOCK_DAILY
                    WHERE TRADE_DT >= '{start_date}' AND TRADE_DT <= '{end_date}'
                      AND (endsWith(S_INFO_WINDCODE, '.SH') OR endsWith(S_INFO_WINDCODE, '.SZ'))
                      AND NOT startsWith(S_INFO_WINDCODE, '200')
                      AND NOT startsWith(S_INFO_WINDCODE, '900')
                      AND IS_ST = 0 AND S_VAL_MV > 0
                )
                WHERE rnk <= {int(micro_mv_rank_cap)}
            )
            SELECT f.date, f.code, argMax(f.value, f.last_update) AS value
            FROM the_quant.factor_values_daily f
            INNER JOIN micro m ON f.date = m.date AND f.code = m.code
            WHERE f.factor = '{fcode}'
              AND f.date >= '{start_date}' AND f.date <= '{end_date}'
            GROUP BY f.date, f.code
            ORDER BY f.date, f.code
            """
        else:
            sql = f"""
            SELECT date, code, argMax(value, last_update) AS value
            FROM the_quant.factor_values_daily
            WHERE factor = '{fcode}'
              AND date >= '{start_date}' AND date <= '{end_date}'
            GROUP BY date, code
            ORDER BY date, code
            """
        logger.info("Fetching factor [%d/%d] %s...", idx, len(factor_list), fcode)
        df = ch.query_df(sql)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["code"] = df["code"].astype(str)
        df["value"] = pd.to_numeric(df["value"], errors="coerce").astype(np.float64)
        df.to_parquet(out_path, index=False)
        written.append(out_path)
    return written


def load_factor_panel(
    factors: Sequence[str],
    index_df: pd.DataFrame,
) -> pd.DataFrame:
    """Load cached factor parquet files and align onto (date, code) index_df."""
    base = index_df[["date", "code"]].drop_duplicates().copy()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize()
    min_d = base["date"].min()
    max_d = base["date"].max()
    codes_set = set(base["code"].unique())

    merged = base.set_index(["date", "code"])
    for fcode in factors:
        p = FACTOR_CACHE_DIR / f"{fcode}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing factor cache {p}. Run --fetch-data first.")
        fdf = pd.read_parquet(p)
        fdf = fdf[(fdf["date"] >= min_d) & (fdf["date"] <= max_d) & (fdf["code"].isin(codes_set))]
        fdf = fdf.drop_duplicates(subset=["date", "code"], keep="last").set_index(["date", "code"])
        merged[fcode] = fdf["value"]
    return merged.reset_index()


def fetch_barra_exposures(
    start_date: str = DEFAULT_CONFIG.dates.is_start,
    end_date: str = DEFAULT_CONFIG.dates.lockbox_end,
    force: bool = False,
    ch: Optional[ClickHouseClient] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pull production barra_cne6.factor_exposure FINAL and factor_return_S for active attribution.

    Strictly uses production `barra_cne6` (never `test_barra_cne6_gao`).
    """
    ensure_dirs()
    exp_path = DATA_DIR / "barra_cne6_exposure.parquet"
    ret_path = DATA_DIR / "barra_cne6_returns.parquet"
    if exp_path.exists() and ret_path.exists() and not force:
        return pd.read_parquet(exp_path), pd.read_parquet(ret_path)
    ch = ch or ClickHouseClient()

    style_factors = (
        "'Size','MidCap','Beta','Momentum','ResidualVolatility',"
        "'Liquidity','Value','EarningsYield','Growth','Profitability','ShortTermReversal'"
    )
    # Monthly/biweekly snapshots or full daily filtered to key styles to keep size modest
    sql_exp = f"""
    SELECT asof_date AS date, code, factor_name, zscore
    FROM barra_cne6.factor_exposure FINAL
    WHERE asof_date >= '{start_date}' AND asof_date <= '{end_date}'
      AND factor_name IN ({style_factors})
    """
    logger.info("Fetching production barra_cne6.factor_exposure FINAL...")
    exp_df = ch.query_df(sql_exp)
    exp_df["date"] = pd.to_datetime(exp_df["date"]).dt.normalize()
    exp_df["code"] = exp_df["code"].astype(str)
    exp_df.to_parquet(exp_path, index=False)

    sql_ret = f"""
    SELECT trade_date AS date, factor_name, ret
    FROM barra_cne6.factor_return_S FINAL
    WHERE trade_date >= '{start_date}' AND trade_date <= '{end_date}'
      AND factor_name IN ({style_factors})
    """
    ret_df = ch.query_df(sql_ret)
    ret_df["date"] = pd.to_datetime(ret_df["date"]).dt.normalize()
    ret_df.to_parquet(ret_path, index=False)
    return exp_df, ret_df


def fetch_latest_snapshot_for_live(
    target_date: Optional[str],
    factors: Sequence[str],
    lookback_days: int = 45,
    ch: Optional[ClickHouseClient] = None,
) -> Tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    """Fetch recent daily bars + latest-date factor values directly from ClickHouse for live signal."""
    ch = ch or ClickHouseClient()
    if target_date is None or target_date.lower() == "latest":
        d_df = ch.query_df("SELECT max(TRADE_DT) AS d FROM wind_db.VW_ASHARE_STOCK_DAILY")
        asof = pd.Timestamp(d_df["d"].iloc[0]).normalize()
    else:
        asof = pd.Timestamp(target_date).normalize()

    start_lb = (asof - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    end_str = asof.strftime("%Y-%m-%d")

    sql_daily = f"""
    SELECT
        TRADE_DT, S_INFO_WINDCODE,
        S_DQ_OPEN, S_DQ_HIGH, S_DQ_LOW, S_DQ_CLOSE, S_DQ_PRECLOSE,
        S_DQ_AVGPRICE, S_DQ_ADJFACTOR,
        S_DQ_ADJOPEN, S_DQ_ADJHIGH, S_DQ_ADJLOW, S_DQ_ADJCLOSE, S_DQ_ADJPRECLOSE,
        S_DQ_LIMIT, S_DQ_STOPPING, UP_DOWN_LIMIT_STATUS, S_DQ_TRADESTATUS,
        S_VAL_MV, S_DQ_MV, S_DQ_AMOUNT, S_DQ_VOLUME, S_DQ_TURN,
        OPER_REV_TTM, NET_PROFIT_PARENT_COMP_TTM, NET_ASSETS_TODAY,
        CITICS_IND_NAME_L1, IS_ST, S_INFO_NAME, S_INFO_LISTDATE, S_INFO_DELISTDATE
    FROM wind_db.VW_ASHARE_STOCK_DAILY
    WHERE TRADE_DT >= '{start_lb}' AND TRADE_DT <= '{end_str}'
      AND (endsWith(S_INFO_WINDCODE, '.SH') OR endsWith(S_INFO_WINDCODE, '.SZ'))
    """
    daily_df = compute_causal_market_features(_normalize_daily_bars_df(ch.query_df(sql_daily)))

    flist = ",".join(f"'{f}'" for f in factors)
    sql_fac = f"""
    SELECT date, code, factor, argMax(value, last_update) AS value
    FROM the_quant.factor_values_daily
    WHERE factor IN ({flist}) AND date = '{end_str}'
    GROUP BY date, code, factor
    """
    fac_long = ch.query_df(sql_fac)
    if not fac_long.empty:
        fac_long["date"] = pd.to_datetime(fac_long["date"]).dt.normalize()
        fac_long["code"] = fac_long["code"].astype(str)
    return asof, daily_df, fac_long


def verify_financial_ann_dt_pit(
    sample_codes: Sequence[str] = ("000001.SZ", "600519.SH"),
    year: int = 2024,
    ch: Optional[ClickHouseClient] = None,
) -> pd.DataFrame:
    """Spot-check that VW_ASHARE_STOCK_DAILY OPER_REV_TTM changes only on/after ANN_DT."""
    ch = ch or ClickHouseClient()
    codes_sql = ",".join(f"'{c}'" for c in sample_codes)
    sql = f"""
    WITH changes AS (
        SELECT S_INFO_WINDCODE AS code, TRADE_DT AS change_dt, OPER_REV_TTM
        FROM (
            SELECT S_INFO_WINDCODE, TRADE_DT, OPER_REV_TTM,
                   lagInFrame(OPER_REV_TTM) OVER (PARTITION BY S_INFO_WINDCODE ORDER BY TRADE_DT) AS prev_rev
            FROM wind_db.VW_ASHARE_STOCK_DAILY
            WHERE S_INFO_WINDCODE IN ({codes_sql})
              AND TRADE_DT BETWEEN '{year}-01-01' AND '{year}-12-31'
        )
        WHERE OPER_REV_TTM != prev_rev AND prev_rev IS NOT NULL
    ),
    anns AS (
        SELECT S_INFO_WINDCODE AS code,
               toDate(concat(substring(ANN_DT,1,4),'-',substring(ANN_DT,5,2),'-',substring(ANN_DT,7,2))) AS ann_dt,
               REPORT_PERIOD
        FROM wind_db.ASHAREINCOME
        WHERE S_INFO_WINDCODE IN ({codes_sql})
          AND STATEMENT_TYPE = '408001000'
          AND ANN_DT >= '{year}0101' AND ANN_DT <= '{year}1231'
    )
    SELECT c.code, c.change_dt, min(a.ann_dt) AS matched_ann_dt,
           dateDiff('day', min(a.ann_dt), c.change_dt) AS lag_days
    FROM changes c
    LEFT JOIN anns a ON c.code = a.code AND a.ann_dt <= c.change_dt
      AND dateDiff('day', a.ann_dt, c.change_dt) <= 10
    GROUP BY c.code, c.change_dt
    ORDER BY c.code, c.change_dt
    """
    return ch.query_df(sql)
