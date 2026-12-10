"""Offline self-contained HTML research report generator with inline SVGs.

Conventions:
- A-share visual convention: positive / gain = red (#d62728), negative / loss = green (#2ca02c).
- Zero external JS/CSS/font CDN dependencies; renders identically offline.
- Strict sanitizer guarantees no 'NaN' or 'None' leaks into HTML and all SVG tags balance.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _fmt_pct(val: object, digits: int = 2, signed: bool = False) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    fmt = f"{{:+0.{digits}f}}%" if signed else f"{{:0.{digits}f}}%"
    return fmt.format(v * 100.0)


def _fmt_num(val: object, digits: int = 2) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def _val_cls(val: object) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(v) or abs(v) < 1e-12:
        return ""
    return "pos" if v > 0 else "neg"


def _build_line_chart_svg(
    series_map: Dict[str, pd.Series],
    title: str,
    width: int = 920,
    height: int = 310,
    is_pct: bool = False,
) -> str:
    """Render clean inline SVG multi-line chart."""
    colors = ["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#7f7f7f"]
    clean = {k: s.dropna() for k, s in series_map.items() if s is not None and not s.dropna().empty}
    if not clean:
        return '<svg width="920" height="80" xmlns="http://www.w3.org/2000/svg"><text x="20" y="40">No data available</text></svg>'

    all_idx = sorted(set().union(*(s.index for s in clean.values())))
    x_map = {dt: i for i, dt in enumerate(all_idx)}
    n_x = max(len(all_idx) - 1, 1)

    all_vals = np.concatenate([s.to_numpy(dtype=np.float64) for s in clean.values()])
    y_min = float(np.nanmin(all_vals))
    y_max = float(np.nanmax(all_vals))
    if abs(y_max - y_min) < 1e-9:
        y_min -= 0.1
        y_max += 0.1
    pad = (y_max - y_min) * 0.08
    y_min -= pad
    y_max += pad

    ml, mr, mt, mb = 64, 24, 34, 42
    pw = width - ml - mr
    ph = height - mt - mb

    def sx(dt: pd.Timestamp) -> float:
        return ml + (x_map[dt] / n_x) * pw

    def sy(val: float) -> float:
        return mt + (1.0 - (val - y_min) / (y_max - y_min)) * ph

    parts: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
        f'<text x="{ml}" y="22" font-size="13" font-weight="600" fill="#1e293b">{html.escape(title)}</text>',
    ]

    # Grid lines (5 horizontal ticks)
    for k in range(5):
        yv = y_min + k * (y_max - y_min) / 4.0
        yy = sy(yv)
        lbl = f"{yv * 100:.0f}%" if is_pct else f"{yv:.2f}"
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{lbl}</text>')

    # X-axis year ticks
    seen_years = set()
    for dt in all_idx:
        yr = pd.Timestamp(dt).year
        if yr not in seen_years:
            seen_years.add(yr)
            xx = sx(dt)
            parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{height - mb}" stroke="#f1f5f9" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{height - mb + 16}" text-anchor="middle" font-size="11" fill="#64748b">{yr}</text>')

    # Series paths (downsample lightly if > 600 points for compact HTML)
    legend_x = ml + 220
    for idx, (label, s) in enumerate(clean.items()):
        col = colors[idx % len(colors)]
        step = max(1, len(s) // 450)
        pts_s = s.iloc[::step]
        if pts_s.index[-1] != s.index[-1]:
            pts_s = pd.concat([pts_s, s.iloc[-1:]])
        pts = " ".join(f"{sx(dt):.1f},{sy(float(v)):.1f}" for dt, v in pts_s.items() if np.isfinite(v))
        sw = "2.2" if idx == 0 else "1.6"
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')
        # Legend item
        lx = legend_x + (idx % 4) * 165
        ly = 21 if idx < 4 else height - 10
        parts.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="{col}" stroke-width="2.4"/>')
        parts.append(f'<text x="{lx + 21}" y="{ly}" font-size="11" fill="#334155">{html.escape(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _build_waterfall_bar_svg(
    waterfall_row: Dict[str, float],
    title: str,
    width: int = 920,
    height: int = 260,
) -> str:
    """Render 4-layer Exclusion vs Alpha waterfall bar SVG."""
    items = [
        ("Delta1a: 调频与摩擦", float(waterfall_row.get("delta_1a_rebal_cost", 0.0))),
        ("Delta1b: 500vs400池差", float(waterfall_row.get("delta_1b_pool_500_400", 0.0))),
        ("Delta2: 规则硬排雷", float(waterfall_row.get("delta_2_hard_excl", 0.0))),
        ("Delta3: 因子尾部剔除", float(waterfall_row.get("delta_3_tail_excl", 0.0))),
        ("Delta4: Alpha多头择优", float(waterfall_row.get("delta_4_alpha_select", 0.0))),
        ("合计: L4-868008", float(waterfall_row.get("total_excess_arith", 0.0))),
    ]
    vals = [v if np.isfinite(v) else 0.0 for _, v in items]
    max_abs = max(max(abs(v) for v in vals), 0.02)
    y_lo = -max_abs * 1.25
    y_hi = max_abs * 1.25

    ml, mr, mt, mb = 60, 24, 36, 48
    pw = width - ml - mr
    ph = height - mt - mb

    def sy(v: float) -> float:
        return mt + (1.0 - (v - y_lo) / (y_hi - y_lo)) * ph

    y0 = sy(0.0)
    slot = pw / len(items)
    bw = slot * 0.55

    parts: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
        f'<text x="{ml}" y="22" font-size="13" font-weight="600" fill="#1e293b">{html.escape(title)}</text>',
        f'<line x1="{ml}" y1="{y0:.1f}" x2="{width - mr}" y2="{y0:.1f}" stroke="#475569" stroke-width="1.2"/>',
    ]

    for i, (lbl, v) in enumerate(items):
        v = v if np.isfinite(v) else 0.0
        cx = ml + (i + 0.5) * slot
        x = cx - bw / 2.0
        yv = sy(v)
        top = min(y0, yv)
        h = max(abs(yv - y0), 1.5)
        col = "#1d4ed8" if i == len(items) - 1 else ("#d62728" if v >= 0 else "#2ca02c")
        parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{col}" rx="3" opacity="0.88"/>')
        ty = top - 6 if v >= 0 else top + h + 13
        parts.append(
            f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="{col}">'
            f'{_fmt_pct(v, 2, signed=True)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 16}" text-anchor="middle" font-size="11" fill="#334155">{html.escape(lbl)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _df_to_html_table(
    df: pd.DataFrame,
    pct_cols: Sequence[str] = (),
    signed_pct_cols: Sequence[str] = (),
    num_cols: Sequence[str] = (),
    highlight_col: Optional[str] = None,
) -> str:
    if df is None or df.empty:
        return "<p class='muted'>暂无数据</p>"
    pct_set = set(pct_cols)
    spct_set = set(signed_pct_cols)
    num_set = set(num_cols)

    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        tds = []
        for c in df.columns:
            val = row[c]
            cls = ""
            if c in spct_set:
                txt = _fmt_pct(val, 2, signed=True)
                cls = _val_cls(val)
            elif c in pct_set:
                txt = _fmt_pct(val, 2, signed=False)
            elif c in num_set:
                txt = _fmt_num(val, 3)
            else:
                txt = "—" if pd.isna(val) else html.escape(str(val))
            if highlight_col and c == highlight_col:
                cls = (cls + " bold").strip()
            tds.append(f'<td class="{cls}">{txt}</td>')
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"


def validate_html_integrity(html_text: str) -> None:
    """Assert generated HTML contains no NaN/None text leaks and balanced SVG tags."""
    for bad in (">NaN<", ">nan<", ">None<", "NaN%", "None%"):
        if bad in html_text:
            raise AssertionError(f"HTML report integrity failed: found forbidden token '{bad}'")
    open_svg = html_text.count("<svg")
    close_svg = html_text.count("</svg>")
    if open_svg != close_svg:
        raise AssertionError(f"Unbalanced SVG tags: open={open_svg}, close={close_svg}")


def generate_html_report(
    output_path: Path,
    meta: Dict[str, str],
    kpi_oos: Dict[str, float],
    kpi_is: Dict[str, float],
    kpi_lockbox: Optional[Dict[str, float]],
    nav_curves: Dict[str, pd.Series],
    excess_curves: Dict[str, pd.Series],
    waterfall_yearly: pd.DataFrame,
    factor_table: pd.DataFrame,
    weighting_table: pd.DataFrame,
    cost_table: pd.DataFrame,
    stress_table: pd.DataFrame,
    monthly_table: pd.DataFrame,
    barra_table: Optional[pd.DataFrame] = None,
    capacity_table: Optional[pd.DataFrame] = None,
    stat_tests: Optional[Dict[str, object]] = None,
) -> Path:
    """Write complete self-contained offline HTML report and verify integrity."""
    # Extract Full OOS waterfall row for headline SVG
    wf_oos_row: Dict[str, float] = {}
    if waterfall_yearly is not None and not waterfall_yearly.empty:
        m_oos = waterfall_yearly["period"].astype(str).str.contains("Full OOS|OOS-1")
        if m_oos.any():
            wf_oos_row = waterfall_yearly.loc[m_oos].iloc[0].to_dict()
        else:
            wf_oos_row = waterfall_yearly.iloc[-1].to_dict()

    svg_nav = _build_line_chart_svg(nav_curves, "净值曲线对比（L0 868008.WI vs L1/L2/L3/L4）", is_pct=False)
    svg_ex = _build_line_chart_svg(excess_curves, "累计超额净值对比（相对 868008.WI）", is_pct=False)
    svg_wf = _build_waterfall_bar_svg(wf_oos_row, "样本外四级瀑布拆解（剔除超额 vs Alpha 择优超额，年化）")

    lb_ex = _fmt_pct(kpi_lockbox.get("excess_ann_geom"), 2, signed=True) if kpi_lockbox else "未解锁"
    lb_ir = _fmt_num(kpi_lockbox.get("ir"), 2) if kpi_lockbox else "—"

    stat_rows = []
    if stat_tests:
        for k, v in stat_tests.items():
            stat_rows.append({"检验项目": k, "统计结果": _fmt_num(v, 4) if isinstance(v, (int, float)) else str(v)})
    stat_df = pd.DataFrame(stat_rows)

    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
           background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; line-height: 1.5; }
    .wrap { max-width: 1120px; margin: 0 auto; }
    .header { background: #0f172a; color: #f8fafc; padding: 22px 26px; border-radius: 10px; margin-bottom: 20px; }
    .header h1 { margin: 0 0 6px 0; font-size: 22px; }
    .header p { margin: 0; color: #cbd5e1; font-size: 13px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 20px; }
    .kpi { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }
    .kpi .lbl { font-size: 12px; color: #64748b; }
    .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
    .card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }
    .card h2 { margin: 0 0 12px 0; font-size: 16px; color: #1e293b; border-left: 4px solid #d62728; padding-left: 10px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { padding: 7px 8px; border-bottom: 1px solid #e2e8f0; text-align: right; }
    th:first-child, td:first-child { text-align: left; }
    th { background: #f1f5f9; color: #334155; font-weight: 600; }
    .pos { color: #d62728; font-weight: 600; }
    .neg { color: #2ca02c; font-weight: 600; }
    .bold { font-weight: 700; }
    .muted { color: #64748b; font-size: 13px; }
    """

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<title>CN_AShare_MicroCap_MultiFactor 研究报告</title>
<style>{css}</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>微盘截面多因子选股研究报告（CN_AShare_MicroCap_MultiFactor）</h1>
    <p>基准：{html.escape(meta.get('benchmark', '868008.WI'))} ｜ 股票池：{html.escape(meta.get('pool', 'Micro400'))} ｜ 主路线：{html.escape(meta.get('weighting', '市值分层规则约束等权'))} ｜ 生成时间：{html.escape(meta.get('generated_at', ''))}</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">OOS 年化净超额 (2020+)</div><div class="val {_val_cls(kpi_oos.get('excess_ann_geom'))}">{_fmt_pct(kpi_oos.get('excess_ann_geom'), 2, True)}</div></div>
    <div class="kpi"><div class="lbl">OOS 信息比率 IR</div><div class="val">{_fmt_num(kpi_oos.get('ir'), 2)}</div></div>
    <div class="kpi"><div class="lbl">OOS 年胜率</div><div class="val">{_fmt_pct(kpi_oos.get('yearly_win_rate'), 1, False)}</div></div>
    <div class="kpi"><div class="lbl">IS 年化净超额 (17-19)</div><div class="val {_val_cls(kpi_is.get('excess_ann_geom'))}">{_fmt_pct(kpi_is.get('excess_ann_geom'), 2, True)}</div></div>
    <div class="kpi"><div class="lbl">Lockbox (25-26) 超额 / IR</div><div class="val">{lb_ex} / {lb_ir}</div></div>
  </div>

  <div class="card">
    <h2>1. 净值与超额曲线（红涨绿跌）</h2>
    {svg_nav}
    <div style="height:12px;"></div>
    {svg_ex}
  </div>

  <div class="card">
    <h2>2. 四级瀑布拆解：剔除超额 vs Alpha 因子择优超额（2017–2026 逐年与分区间）</h2>
    {svg_wf}
    <div style="height:12px;"></div>
    {_df_to_html_table(
        waterfall_yearly,
        signed_pct_cols=[
            "L0_868008_ret", "L4_strategy_ret", "geom_excess_L4_L0",
            "delta_1a_rebal_cost", "delta_1b_pool_500_400",
            "delta_2_hard_excl", "delta_3_tail_excl", "delta_excl_total",
            "delta_4_alpha_select", "total_excess_arith",
        ],
        pct_cols=["te_ann"],
        num_cols=["ir"],
        highlight_col="period",
    )}
  </div>

  <div class="card">
    <h2>3. 样本内（2017–2019）入选正交单因子体检</h2>
    {_df_to_html_table(
        factor_table,
        pct_cols=["min_cov"],
        signed_pct_cols=["top20_ann", "excl20_ann"],
        num_cols=["ic_h", "icir_h", "ic_size_neu", "ic_2017", "ic_2018", "ic_2019", "ac5", "mv_corr"],
        highlight_col="factor",
    )}
  </div>

  <div class="card">
    <h2>4. 权重方案与执行机制对照（规则约束等权 vs 温和倾斜 vs 无协方差轻量 LP）</h2>
    {_df_to_html_table(
        weighting_table,
        signed_pct_cols=["ann_ret", "excess_ann_geom", "max_dd", "max_excess_dd"],
        pct_cols=["tracking_error", "yearly_win_rate"],
        num_cols=["sharpe", "ir", "nw_t", "ann_turnover_2way"],
        highlight_col="variant",
    )}
  </div>

  <div class="card">
    <h2>5. 成本敏感性与资金容量（固定四档 + 平方根流动性冲击）</h2>
    {_df_to_html_table(
        cost_table,
        signed_pct_cols=["ann_ret", "excess_ann_geom", "max_excess_dd"],
        pct_cols=["tracking_error", "yearly_win_rate"],
        num_cols=["ir", "ann_turnover_2way"],
        highlight_col="cost_tier",
    )}
    <div style="height:12px;"></div>
    {_df_to_html_table(
        capacity_table if capacity_table is not None else pd.DataFrame(),
        num_cols=["hist_median_p10_cap_M", "hist_median_med_cap_M", "crash_2024Feb_p10_cap_M"],
    )}
  </div>

  <div class="card">
    <h2>6. 极端压力行情与 1–12 月日历效应</h2>
    {_df_to_html_table(
        stress_table,
        signed_pct_cols=[c for c in stress_table.columns if c not in ("regime", "start", "end")],
        highlight_col="regime",
    )}
    <div style="height:12px;"></div>
    {_df_to_html_table(
        monthly_table,
        signed_pct_cols=["mean_strat", "mean_bench", "mean_excess", "worst_excess"],
        pct_cols=["win_rate"],
    )}
  </div>

  <div class="card">
    <h2>7. 统计显著性审计（NW-t / Bootstrap / DSR / PBO）与 Barra CNE6 主动风格暴露</h2>
    {_df_to_html_table(stat_df)}
    <div style="height:12px;"></div>
    {_df_to_html_table(
        barra_table if barra_table is not None else pd.DataFrame(),
        pct_cols=["coverage_mean"],
        num_cols=["port_mean_z", "bench_mean_z", "active_mean_z", "active_std_z"],
        highlight_col="style",
    )}
  </div>
</div>
</body>
</html>
"""
    validate_html_integrity(html_doc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
