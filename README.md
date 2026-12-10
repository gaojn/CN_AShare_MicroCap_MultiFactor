# CN_AShare_MicroCap_MultiFactor

面向 A 股微盘股的截面多因子增强选股研究与实盘信号框架，目标是在真实微盘交易规则与滑点口径下跑赢万得微盘股全收益指数（`868008.WI`），聚焦 **`2020-01-01 ~ 2026-12-09` 样本外净超额 > 5% 且高年胜率**（同时验证 `2017 / 2018 / 2019` 样本内三年正超额），并精确拆解 **「剔除超额」与「Alpha 因子择优超额」**。

---

## 目录结构

```text
CN_AShare_MicroCap_MultiFactor/
├── README.md                       # 项目说明与服务器部署命令
├── PLAN.md                         # 研究与工程规划文档
├── requirements.txt                # Python 依赖
├── pytest.ini                      # pytest 配置
├── .gitignore                      # 忽略缓存、数据、密钥与产物
├── .env.example                    # ClickHouse 环境变量模板
├── src/                            # 核心策略与研究库
│   ├── __init__.py
│   ├── config.py                   # 预登记常数、切分口径、候选因子与成本配置
│   ├── data_loader.py              # ClickHouse 数据拉取与按年本地缓存
│   ├── universe_builder.py         # PIT Micro400/500 构建、硬排雷与 868008 对账
│   ├── factor_audit.py             # IS (2017-2019) 因子体检与正交精选
│   ├── factor_selector.py          # 截面预处理与极简合成（EW_RANK / CAT_EW / ROLL_ICIR）
│   ├── portfolio_constructor.py    # L1-L4 组合构建（市值分层约束等权 / Score-Tilt / 轻量LP）
│   ├── backtest_engine.py          # A股微盘 T+1 真实执行引擎（资金守恒/涨跌停/冲击模型）
│   ├── stat_audit.py               # 四级瀑布归因、NW-t/DSR/PBO、Barra CNE6、容量与压力测试
│   └── generate_report.py          # 离线自包含 HTML 研报（内联 SVG）
├── scripts/                        # 命令行可执行入口
│   ├── run_pipeline.py             # 一键端到端研究回测管线（支持 Lockbox 锁/解锁）
│   └── daily_micro_signal.py       # 每日收盘后实盘选股与调仓清单生成
├── tests/                          # 10 项红线单元测试
│   └── test_pit_and_exec.py
├── data/                           # ClickHouse 本地 parquet 缓存
└── results/                        # 评测表格、净值面板、信号 CSV 与 HTML 研报
```

---

## 服务器部署与运行步骤

### 1. 复制到服务器并安装依赖

```bash
rsync -avz --exclude 'data/*.parquet' --exclude 'data/factors/' \
  --exclude 'results/*' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.env' \
  ./CN_AShare_MicroCap_MultiFactor/ user@your-server:~/CN_AShare_MicroCap_MultiFactor/

cd ~/CN_AShare_MicroCap_MultiFactor
pip install -r requirements.txt
```

### 2. 配置 ClickHouse 凭证

```bash
cp .env.example .env
# 编辑 .env 填入 CLICKHOUSE_WIND_PASSWORD，或直接 export：
export CLICKHOUSE_WIND_PASSWORD='your_password'
```

### 3. 运行 10 项红线单元测试

```bash
pytest -v
```

### 4. 拉取数据并跑通研究管线

```bash
# 第一步：从 ClickHouse 按年拉取 2016-2026 统一缓存，并跑 IS (2017-2019) + OOS-1 (2020-2024)
# （Lockbox 2025-2026 默认锁定）
python3 scripts/run_pipeline.py --fetch-data --pool 400 --n-stocks 80 --horizon 10

# 可选：同步跑 Micro500 对照（直接复用已缓存日线与因子）
python3 scripts/run_pipeline.py --pool 500 --n-stocks 80 --horizon 10

# 第二步：确认全部口径冻结后，单次解锁 Lockbox (2025-2026) 生成最终报告
python3 scripts/run_pipeline.py --pool 400 --n-stocks 80 --horizon 10 --unlock-lockbox
```

### 5. 每日收盘后实盘选股脚本

```bash
# 首次建仓（无持仓文件）
python3 scripts/daily_micro_signal.py --date latest --capital 10000000 --pool 400 --n-stocks 80 --method stratified_ew

# 有状态调仓（读入 current_holdings.csv，应用 1.5x Buffer 输出 SELL/HOLD/BUY/BACKUP_01..20）
python3 scripts/daily_micro_signal.py --date latest --holdings current_holdings.csv --capital 10000000 --pool 400 --n-stocks 80
```
