"""Pre-registered configuration for CN_AShare_MicroCap_MultiFactor.

All paths are relative to the repository root so the project can be copied
directly to a remote Linux server and executed without local path edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FACTOR_CACHE_DIR = DATA_DIR / "factors"
RESULTS_DIR = PROJECT_ROOT / "results"


def _load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE lines from project .env or ~/.env if env vars are unset."""
    for candidate in (PROJECT_ROOT / ".env", Path.home() / ".env"):
        if not candidate.is_file():
            continue
        try:
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except OSError:
            continue


_load_dotenv_if_present()


@dataclass(frozen=True)
class ClickHouseConfig:
    host: str = os.environ.get("CLICKHOUSE_HOST", "124.222.224.45")
    port: int = int(os.environ.get("CLICKHOUSE_PORT", "18123"))
    username: str = os.environ.get("CLICKHOUSE_USER", "dw_player")
    password: str = os.environ.get("CLICKHOUSE_WIND_PASSWORD", "")
    default_db: str = "wind_db"
    connect_timeout: int = 30
    send_receive_timeout: int = 300


@dataclass(frozen=True)
class DateSplits:
    warmup_start: str = "2016-01-04"
    warmup_end: str = "2016-12-30"
    is_start: str = "2017-01-03"
    is_end: str = "2019-12-31"
    oos1_start: str = "2020-01-02"
    oos1_end: str = "2024-12-31"
    lockbox_start: str = "2025-01-02"
    lockbox_end: str = "2026-12-10"
    new_nine_articles_date: str = "2024-04-30"
    chinext_20pct_date: str = "2020-08-24"
    index_868008_monthly_date: str = "2025-01-02"


@dataclass(frozen=True)
class UniverseConfig:
    pool_sizes: Tuple[int, ...] = (400, 500)
    default_pool_size: int = 400
    min_list_calendar_days: int = 90  # ~60 trading days
    min_close_price: float = 1.5
    min_adv_20d: float = 10_000_000.0  # 1,000 万 RMB
    main_board_rev_floor_post_2024: float = 300_000_000.0  # 3 亿 RMB
    star_chinext_rev_floor_post_2024: float = 100_000_000.0  # 1 亿 RMB
    hist_rev_floor_pre_2024: float = 100_000_000.0  # 1 亿 RMB historical regime
    require_positive_net_assets: bool = True


@dataclass(frozen=True)
class FactorSpec:
    code: str
    cluster: str
    role: str  # "tail_exclusion" | "alpha_selection" | "fundamental_anchor"
    expected_dir: int  # +1 or -1 (economic prior; verified strictly in IS)
    note: str = ""


# Verified ClickHouse clean single-factor candidate pool (non-analyst, non-GP,
# non-composite; no hidden onret_low_vol_60d legs).
CANDIDATE_FACTOR_SPECS: Tuple[FactorSpec, ...] = (
    # Cluster 1: Order Flow / Microstructure Crowding (Tail-Exclusion Dominant)
    FactorSpec("l2_init_buy_peer_rank", "order_flow", "tail_exclusion", -1, "L2主动买同业分位(低拥挤)"),
    FactorSpec("l2_buy_ind_resid_d09", "order_flow", "tail_exclusion", -1, "L2买单行业残差"),
    FactorSpec("l2_ad_init_large_ma20", "order_flow", "alpha_selection", 1, "L2主动大单结构"),
    # Cluster 2: Upside Volatility / Lottery Skewness (Tail-Exclusion Dominant)
    FactorSpec("rvar_up_20d", "volatility_skew", "tail_exclusion", -1, "20日上行已实现方差(防暴涨妖股)"),
    FactorSpec("rvar_up_40d", "volatility_skew", "tail_exclusion", -1, "40日上行已实现方差"),
    FactorSpec("skew_20d", "volatility_skew", "tail_exclusion", -1, "20日收益偏度(低彩票偏度)"),
    FactorSpec("skew_40d", "volatility_skew", "tail_exclusion", -1, "40日收益偏度(低换手)"),
    FactorSpec("overnight_ind_excess_20d", "volatility_skew", "tail_exclusion", -1, "20日隔夜行业异常偏离"),
    FactorSpec("vol_20d", "volatility_skew", "tail_exclusion", -1, "20日波动率(对照:仅空头避坑)"),
    # Cluster 3: Volume-Price Intraday / Divergence (Top-Alpha Selection)
    FactorSpec("vwap_close_diff_20d", "volume_price", "alpha_selection", 1, "20日VWAP-Close偏离(日内承接)"),
    FactorSpec("volcr_high_corr_20d", "volume_price", "alpha_selection", -1, "20日量排名-高价相关(防高位放量)"),
    FactorSpec("volcr_high_corr_40d", "volume_price", "alpha_selection", -1, "40日量排名-高价相关"),
    FactorSpec("corr_close_volume_20d", "volume_price", "alpha_selection", -1, "20日量价相关"),
    # Cluster 4: High-Coverage Money Flow Structure (Top-Alpha Selection)
    FactorSpec("mf_sg_med_exlarge_ma20", "money_flow", "alpha_selection", 1, "20日中单/超大单资金结构"),
    FactorSpec("mf_sg_med_exlarge_ma10", "money_flow", "alpha_selection", 1, "10日中单/超大单资金结构"),
    FactorSpec("mf_tn_med_small_ma20", "money_flow", "alpha_selection", 1, "20日中单/小单资金结构"),
    # Cluster 5: Reversal & Co-Momentum (Alpha Selection)
    FactorSpec("industry_co_momentum_20d", "reversal_trend", "alpha_selection", 1, "20日行业协同补涨动量"),
    FactorSpec("ret_20d", "reversal_trend", "alpha_selection", -1, "20日短期反转(单边市对照)"),
    FactorSpec("ret_60d", "reversal_trend", "alpha_selection", -1, "60日中期反转"),
    # Cluster 6: Fundamental Value / Profitability / Growth (Low-Turnover Anchors)
    FactorSpec("pb_roe_q_crdiff", "fundamental", "fundamental_anchor", -1, "PB-ROE截面排名差(低换手)"),
    FactorSpec("imv", "fundamental", "fundamental_anchor", -1, "内在市值偏离"),
    FactorSpec("imv_std_10d", "fundamental", "alpha_selection", -1, "内在市值残差10日波动(高频对照)"),
    FactorSpec("imv_std_20d", "fundamental", "alpha_selection", -1, "内在市值残差20日波动"),
    FactorSpec("npg_pe_q_crdiff", "fundamental", "fundamental_anchor", 1, "净利增速-估值排名差"),
    FactorSpec("sales_q_g_yoy", "fundamental", "fundamental_anchor", 1, "单季营收同比增速"),
    FactorSpec("gp_q_g_yoy", "fundamental", "fundamental_anchor", 1, "单季毛利同比增速"),
    FactorSpec("ep_q", "fundamental", "fundamental_anchor", 1, "单季盈利收益率"),
    FactorSpec("bp", "fundamental", "fundamental_anchor", 1, "账面市值比"),
    FactorSpec("cfop_ttm", "fundamental", "fundamental_anchor", 1, "经营现金流市值比"),
    FactorSpec("roe_ex_q", "fundamental", "fundamental_anchor", 1, "扣非单季ROE"),
    # Liquidity / Turnover references (for audit & turnover checks)
    FactorSpec("illiq_20d", "liquidity", "tail_exclusion", 1, "20日非流动性"),
    FactorSpec("turn_20d", "liquidity", "tail_exclusion", -1, "20日换手率"),
)

# Pre-registered core orthogonal shortlist from IS (2017-2019) audit (pairwise |corr| <= 0.35).
# Formal IS audit in factor_audit.py verifies and can re-derive/confirm this exact set.
CORE_ORTHOGONAL_FACTORS: Tuple[str, ...] = (
    "l2_init_buy_peer_rank",     # Role A: order-flow crowding tail exclusion (-1)
    "skew_40d",                  # Role A: low-turnover lottery skew exclusion (-1)
    "vwap_close_diff_20d",       # Role B: sharp top-alpha intraday volume-price (+1)
    "mf_sg_med_exlarge_ma20",    # Role B: pure long-alpha money flow (+1)
    "volcr_high_corr_20d",       # Role B: high-price volume divergence (-1)
    "industry_co_momentum_20d",  # Role B: orthogonal industry co-momentum (+1)
    "pb_roe_q_crdiff",           # Role C: low-turnover valuation-profitability anchor (-1)
    "sales_q_g_yoy",             # Role C: low-turnover fundamental growth anchor (+1)
)

TAIL_EXCLUSION_FACTORS: Tuple[str, ...] = (
    "l2_init_buy_peer_rank",
    "skew_40d",
    "rvar_up_20d",
    "volcr_high_corr_20d",
)


@dataclass(frozen=True)
class SelectionConfig:
    min_yearly_coverage: float = 0.85
    min_stock_factor_ratio: float = 0.80
    max_factors: int = 8
    min_factors: int = 5
    max_pairwise_corr: float = 0.55
    mad_n: float = 3.0
    roll_icir_window: int = 120
    roll_icir_min_weight: float = 0.05
    roll_icir_max_weight: float = 0.30
    tail_drop_pct: float = 0.40  # L3 drops worst 40%, keeps best 60% equal-weighted


@dataclass(frozen=True)
class PortfolioConfig:
    default_n: int = 80
    grid_n: Tuple[int, ...] = (50, 80, 100)
    default_h: int = 10
    grid_h: Tuple[int, ...] = (5, 10, 20)
    size_tiers: int = 4
    buffer_mult: float = 1.5
    ind_rel_cap: float = 0.08
    ind_abs_cap: float = 0.20
    score_tilt_strength: float = 0.40  # maps to ~[0.6x, 1.4x] around 1/N
    lp_w_max: float = 0.02
    lp_ind_tol: float = 0.05
    lp_mv_tol_sigma: float = 0.15
    lp_gamma_to: float = 0.0025
    default_drift_mode: str = "band_30pct"  # "no_touch" | "full_rebalance" | "band_30pct"
    default_buy_blocked_mode: str = "rollover"  # "cash" | "rollover"


@dataclass(frozen=True)
class CostConfig:
    baseline_buy_bps: float = 10.0
    baseline_sell_bps: float = 15.0
    fixed_tiers: Tuple[Tuple[str, float, float], ...] = (
        ("pure_fee_3_8bps", 3.0, 8.0),
        ("baseline_10_15bps", 10.0, 15.0),
        ("strict_20_25bps", 20.0, 25.0),
        ("extreme_30_35bps", 30.0, 35.0),
    )
    # Sqrt impact: impact_bps = c0_bps + c1 * sigma_daily * sqrt(trade_val / adv_20) * 1e4
    sqrt_c0_buy_bps: float = 3.0
    sqrt_c0_sell_bps: float = 8.0
    sqrt_c1: float = 0.25
    aum_tiers: Tuple[float, ...] = (10_000_000.0, 30_000_000.0, 50_000_000.0)
    max_participation_rates: Tuple[float, ...] = (0.05, 0.10)


STRESS_REGIMES: Dict[str, Tuple[str, str]] = {
    "2017-2018_micro_bear": ("2017-01-03", "2018-12-28"),
    "2021Q1_bluechip_peak": ("2021-01-04", "2021-02-26"),
    "2024Q1_liquidity_crash": ("2024-01-02", "2024-02-08"),
    "2024Apr_new_nine_shock": ("2024-04-01", "2024-04-30"),
    "2024Sep_924_short_squeeze": ("2024-09-24", "2024-10-15"),
}


@dataclass(frozen=True)
class ProjectConfig:
    ch: ClickHouseConfig = field(default_factory=ClickHouseConfig)
    dates: DateSplits = field(default_factory=DateSplits)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    benchmark_code: str = "868008.WI"
    total_screened_trials_m: int = 402
    cscv_n_blocks: int = 10
    bootstrap_n: int = 2000
    bootstrap_block_days: int = 20
    random_seed: int = 42


DEFAULT_CONFIG = ProjectConfig()


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FACTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_factor_spec_map() -> Dict[str, FactorSpec]:
    return {spec.code: spec for spec in CANDIDATE_FACTOR_SPECS}
