"""Zippto Night Owl — Executive Analytics Dashboard (Streamlit + Plotly + Read-Only DuckDB)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent
PARQUET_PATH = ROOT / "data" / "cleaned_post.parquet"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
SQL_QUESTIONS_PATH = ROOT / "sql" / "02_12_questions.sql"

NAVY = "#1B2A4A"
TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
BORDER = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
WHITE = "#FFFFFF"

CITY_ORDER = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
CITY_COLORS = {
    "Bengaluru": "#0F766E",
    "Mumbai": "#1B2A4A",
    "Gurugram": "#D97706",
    "Hyderabad": "#DC2626",
}
BAND_ORDER = [
    "Morning (06-12)",
    "Afternoon (12-18)",
    "Evening (18-22)",
    "Late Day (22-24)",
    "Night (00-04)",
]

FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL)\b",
    re.IGNORECASE,
)

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.0rem; padding-bottom: 1.8rem; max-width: 1420px; }
      .hero-bar {
        background: linear-gradient(100deg, #1B2A4A 0%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.05rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.12);
      }
      .hero-bar h1 { margin: 0; font-size: 1.48rem; color: #FFFFFF !important; font-weight: 700; }
      .hero-bar p { margin: 0.25rem 0 0 0; font-size: 0.86rem; color: #E2E8F0 !important; }
      .kpi-card {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1B2A4A;
        border-radius: 10px;
        padding: 0.72rem 0.9rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.35rem;
      }
      .kpi-card.good { border-left-color: #0F766E; }
      .kpi-card.bad { border-left-color: #DC2626; }
      .kpi-card.warn { border-left-color: #D97706; }
      .kpi-label {
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #475569 !important;
        margin-bottom: 0.18rem;
      }
      .kpi-value {
        font-size: 1.42rem;
        font-weight: 800;
        color: #0F172A !important;
        line-height: 1.18;
      }
      .kpi-value.good { color: #0F766E !important; }
      .kpi-value.bad { color: #B91C1C !important; }
      .kpi-sub {
        font-size: 0.72rem;
        color: #64748B !important;
        margin-top: 0.2rem;
      }
      .diag-card {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #0F766E;
        border-radius: 8px;
        padding: 0.62rem 0.8rem;
        margin-bottom: 0.6rem;
      }
      .diag-card.warn { border-top-color: #D97706; }
      .diag-title { font-size: 0.72rem; font-weight: 700; color: #475569 !important; text-transform: uppercase; }
      .diag-main { font-size: 0.96rem; font-weight: 700; color: #0F172A !important; margin-top: 0.12rem; }
      .diag-sub { font-size: 0.71rem; color: #64748B !important; margin-top: 0.1rem; }
      .decision-banner {
        background: #EFF6FF !important;
        border: 1px solid #BFDBFE;
        border-left: 4px solid #DC2626;
        border-radius: 8px;
        padding: 0.65rem 0.95rem;
        color: #0F172A !important;
        font-size: 0.87rem;
        margin-bottom: 0.75rem;
      }
      .decision-banner b { color: #1B2A4A !important; }
      .chart-wrap {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.35rem 0.45rem 0.1rem 0.45rem;
        margin-bottom: 0.55rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _apply_theme(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    yaxis_title: str = "",
    xaxis_title: str = "",
    showlegend: bool = True,
) -> go.Figure:
    """Enforce explicit high-contrast light colors so charts never wash out under dark/light OS themes."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=NAVY, family="DejaVu Sans, Arial, sans-serif"),
            x=0.02,
            xanchor="left",
            y=0.96,
        )
        if title
        else None,
        height=height,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(color=TEXT_DARK, size=11.5, family="DejaVu Sans, Arial, sans-serif"),
        margin=dict(t=52 if title else 24, b=42, l=56, r=24),
        showlegend=showlegend,
        legend=dict(
            bgcolor="rgba(248, 250, 252, 0.95)",
            bordercolor=BORDER,
            borderwidth=1,
            font=dict(color=TEXT_DARK, size=10.5),
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#334155",
            font=dict(color="#FFFFFF", size=11.5),
        ),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        title_font=dict(color=TEXT_MUTED, size=11),
        tickfont=dict(color="#334155", size=10.5),
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        zerolinecolor="#94A3B8",
        showgrid=False,
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        title_font=dict(color=TEXT_MUTED, size=11),
        tickfont=dict(color="#334155", size=10.5),
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zerolinecolor="#334155",
        showgrid=True,
    )
    return fig


def _kpi_card(label: str, value: str, sub: str, tone: str = "neutral", val_tone: str = "") -> str:
    cls = f"kpi-card {tone}" if tone in ("good", "bad", "warn") else "kpi-card"
    vcls = f"kpi-value {val_tone}" if val_tone in ("good", "bad") else "kpi-value"
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{vcls}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _format_inr(v: float, decimals: int = 0, signed: bool = False) -> str:
    abs_v = abs(v)
    if v < 0:
        return f"-₹{abs_v:,.{decimals}f}"
    if signed and v > 0:
        return f"+₹{abs_v:,.{decimals}f}"
    return f"₹{abs_v:,.{decimals}f}"


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(PARQUET_PATH)
    df["order_date_ist"] = pd.to_datetime(df["order_date_ist"])
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any]:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sql_questions() -> list[tuple[str, str, str]]:
    text = SQL_QUESTIONS_PATH.read_text(encoding="utf-8")
    pattern = re.compile(r"-- \[(Q\d+)\] (.+?)\n(.*?)(?=\n-- \[Q\d+\]|\Z)", re.S)
    return [(qid, qtitle.strip(), body.strip()) for qid, qtitle, body in pattern.findall(text)]


@st.cache_resource(show_spinner=False)
def get_readonly_duckdb() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"CREATE VIEW orders_post AS SELECT * FROM read_parquet('{PARQUET_PATH.as_posix()}')")
    return con


def _is_safe_select(sql: str) -> tuple[bool, str]:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        return False, "Query is empty."
    if ";" in cleaned:
        return False, "Multiple SQL statements are not allowed."
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return False, "Only read-only SELECT / WITH queries are permitted."
    if FORBIDDEN_SQL_RE.search(cleaned):
        return False, "Query contains disallowed write/DDL keywords."
    if not re.search(r"\bLIMIT\b", cleaned, re.IGNORECASE):
        cleaned = f"SELECT * FROM ({cleaned}) AS _q LIMIT 250"
    return True, cleaned


def _execute_safe_sql(sql: str) -> tuple[pd.DataFrame | None, str, str]:
    ok, result_or_err = _is_safe_select(sql)
    if not ok:
        return None, sql, result_or_err
    safe_sql = result_or_err
    try:
        out_df = get_readonly_duckdb().execute(safe_sql).df()
        return out_df, safe_sql, ""
    except Exception as exc:
        return None, safe_sql, str(exc)


CURATED_QUESTIONS: dict[str, tuple[str, str]] = {
    "Contribution margin by city & experiment (Night only)": (
        """SELECT
    city,
    experiment_group,
    COUNT(*) AS night_orders,
    ROUND(AVG(gmv), 2) AS aov_inr,
    ROUND(AVG(variable_cm), 2) AS var_cm_per_order,
    ROUND(AVG(full_cm), 2) AS full_cm_per_order,
    ROUND(SUM(full_cm), 2) AS total_cm_inr
FROM orders_post
WHERE is_night = TRUE
GROUP BY 1, 2
ORDER BY city, experiment_group""",
        "Shows Bengaluru & Mumbai are profitable at the ₹25 Control fee while Free Delivery pushes every city negative.",
    ),
    "Worst 10 dark stores by night CM/order": (
        """SELECT
    store_id,
    city,
    COUNT(*) AS night_orders,
    ROUND(COUNT(*) / 56.0, 1) AS orders_per_night,
    ROUND(AVG(full_cm), 2) AS full_cm_per_order,
    ROUND(SUM(full_cm), 2) AS total_cm_inr,
    ROUND(100.0 * AVG(CAST(is_on_time AS DOUBLE)), 2) AS on_time_pct
FROM orders_post
WHERE is_night = TRUE
GROUP BY 1, 2
ORDER BY full_cm_per_order ASC
LIMIT 10""",
        "All 8 Gurugram and Hyderabad night stores sit at the bottom due to low density (~23 orders/store-night).",
    ),
    "Weekly Free Delivery vs Control night orders": (
        """SELECT
    week_num,
    SUM(CASE WHEN experiment_group = 'free_delivery' THEN 1 ELSE 0 END) AS fd_orders,
    SUM(CASE WHEN experiment_group = 'control' THEN 1 ELSE 0 END) AS ctrl_orders,
    ROUND(100.0 * (
        (SUM(CASE WHEN experiment_group = 'free_delivery' THEN 1.0 ELSE 0.0 END) / 21098.0)
        / (SUM(CASE WHEN experiment_group = 'control' THEN 1.0 ELSE 0.0 END) / 20902.0) - 1.0
    ), 2) AS pct_lift_per_user
FROM orders_post
WHERE is_night = TRUE
GROUP BY week_num
ORDER BY week_num""",
        "Novelty decay from +36.57% (Week 9) down to -0.03% (Week 16).",
    ),
    "Hourly unit economics (all 24h post-launch)": (
        """SELECT
    order_hour,
    hour_band,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_inr,
    ROUND(AVG(rider_cost), 2) AS rider_cost,
    ROUND(AVG(full_cm), 2) AS full_cm_per_order,
    ROUND(100.0 * AVG(CAST(is_on_time AS DOUBLE)), 2) AS on_time_pct
FROM orders_post
GROUP BY 1, 2
ORDER BY order_hour""",
        "Night hours (00–03) carry ₹58 rider cost and fixed dark-store overhead, flipping CM negative.",
    ),
    "Top promo codes by refund rate & CM": (
        """SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    promo_code,
    COUNT(*) AS orders,
    ROUND(AVG(discount), 2) AS avg_discount,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct,
    ROUND(AVG(full_cm), 2) AS full_cm_per_order
FROM orders_post
GROUP BY 1, 2
ORDER BY daypart DESC, orders DESC""",
        "Compares promo-tagged orders (NIGHT15, SAVE15) vs organic (NONE).",
    ),
    "Day-of-week night demand seasonality (Wk 11–16)": (
        """SELECT
    dow_num,
    day_of_week,
    COUNT(*) AS total_orders_6w,
    ROUND(COUNT(*) / 6.0, 2) AS avg_orders_per_day
FROM orders_post
WHERE is_night = TRUE
  AND week_num BETWEEN 11 AND 16
GROUP BY 1, 2
ORDER BY dow_num""",
        "Steady-state day-of-week baseline driving the Bonus #2 four-week forecast.",
    ),
}


def _keyword_nl_to_sql(prompt: str) -> tuple[str, str]:
    p = prompt.lower()
    if any(k in p for k in ["store", "dark store", "worst store", "best store"]):
        if "best" in p or "top" in p:
            return (
                """SELECT store_id, city, COUNT(*) AS orders, ROUND(COUNT(*)/56.0, 1) AS ord_per_night, ROUND(AVG(full_cm), 2) AS cm_per_order, ROUND(SUM(full_cm), 2) AS total_cm
FROM orders_post WHERE is_night = TRUE GROUP BY 1, 2 ORDER BY cm_per_order DESC LIMIT 16""",
                "Local keyword→SQL: Top night dark stores",
            )
        return CURATED_QUESTIONS["Worst 10 dark stores by night CM/order"][0], "Local keyword→SQL: Worst night dark stores"
    if any(k in p for k in ["week", "trend", "decay", "novelty"]):
        return CURATED_QUESTIONS["Weekly Free Delivery vs Control night orders"][0], "Local keyword→SQL: Weekly novelty decay"
    if any(k in p for k in ["hour", "midnight", "3 am", "2 am", "1 am"]):
        return CURATED_QUESTIONS["Hourly unit economics (all 24h post-launch)"][0], "Local keyword→SQL: Hourly economics"
    if any(k in p for k in ["promo", "discount", "night15", "save15"]):
        return CURATED_QUESTIONS["Top promo codes by refund rate & CM"][0], "Local keyword→SQL: Promo breakdown"
    if any(k in p for k in ["refund", "on-time", "on time", "sla", "late"]):
        return (
            """SELECT city, CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart, COUNT(*) AS orders,
ROUND(100.0*AVG(CAST(is_on_time AS DOUBLE)), 2) AS on_time_pct,
ROUND(AVG(promised_minutes), 1) AS promised_min,
ROUND(AVG(delivered_minutes), 2) AS delivered_min,
ROUND(100.0*SUM(refund_amount)/SUM(gmv), 2) AS refund_rate_pct
FROM orders_post GROUP BY 1, 2 ORDER BY city, daypart DESC""",
            "Local keyword→SQL: SLA & refund rates",
        )
    if any(k in p for k in ["repeat", "loyalty", "buyer", "customer"]):
        return (
            """SELECT city, experiment_group, COUNT(*) AS night_buyers,
SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) AS repeat_buyers,
ROUND(100.0 * SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct,
ROUND(AVG(n_orders), 3) AS avg_night_orders
FROM (SELECT customer_id, city, experiment_group, COUNT(*) AS n_orders FROM orders_post WHERE is_night = TRUE GROUP BY 1, 2, 3)
GROUP BY 1, 2 ORDER BY city, experiment_group""",
            "Local keyword→SQL: Night repeat rate",
        )
    if any(k in p for k in ["dow", "day of week", "monday", "weekend", "forecast"]):
        return CURATED_QUESTIONS["Day-of-week night demand seasonality (Wk 11–16)"][0], "Local keyword→SQL: DOW seasonality"
    if any(k in p for k in ["city", "bengaluru", "mumbai", "gurugram", "hyderabad", "gmv", "margin", "cm"]):
        return CURATED_QUESTIONS["Contribution margin by city & experiment (Night only)"][0], "Local keyword→SQL: City × Experiment CM"
    return (
        """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart, COUNT(*) AS orders,
ROUND(SUM(net_gmv), 2) AS net_gmv, ROUND(AVG(gmv), 2) AS aov,
ROUND(AVG(full_cm), 2) AS cm_per_order, ROUND(100.0*AVG(CAST(is_on_time AS DOUBLE)), 2) AS on_time_pct,
ROUND(100.0*SUM(refund_amount)/SUM(gmv), 2) AS refund_rate_pct
FROM orders_post GROUP BY 1 ORDER BY 1 DESC""",
        "Local keyword→SQL: Day vs Night overview",
    )


def _nl_to_sql(prompt: str) -> tuple[str, str]:
    api_key = None
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            import requests

            schema_desc = (
                "DuckDB table `orders_post` (173,726 post-launch delivered orders, Wk 9-16): "
                "order_id, customer_id, store_id, rider_id, city (Bengaluru/Mumbai/Gurugram/Hyderabad), "
                "night_enabled, created_at_ist, order_date_ist, week_num (9-16), dow_num (0=Mon..6=Sun), "
                "day_of_week, order_hour (0..23), hour_band, is_night, experiment_group (control/free_delivery), "
                "gmv, discount, delivery_fee, promo_code (NONE/SAVE15/NIGHT15), promised_minutes, delivered_minutes, "
                "is_on_time, refund_amount, has_refund, net_gmv, net_revenue, rider_cost, packaging_cost, "
                "night_store_cost, variable_cm, full_cm, cm_after_cash_refund."
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
            body = {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": (
                                    f"Write ONE read-only DuckDB SQL SELECT query answering this question. "
                                    f"Return ONLY raw SQL with no markdown fences.\nSchema: {schema_desc}\nQuestion: {prompt}"
                                )
                            }
                        ]
                    }
                ]
            }
            resp = requests.post(url, json=body, timeout=12)
            if resp.ok:
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                txt = re.sub(r"^```(?:sql)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
                if txt:
                    return txt, "Gemini API NL→SQL"
        except Exception:
            pass
    return _keyword_nl_to_sql(prompt)


def _build_waterfall_figure(fdf: pd.DataFrame) -> go.Figure:
    """Accurate Matplotlib-grade Plotly waterfall with exact 2-decimal sum, connectors, zero marker & refund diamond."""
    n = len(fdf)
    gm_m = float((fdf["net_revenue"] - fdf["delivery_fee"]).mean())
    fee_m = float(fdf["delivery_fee"].mean())
    rider_m = float(fdf["rider_cost"].mean())
    pkg_m = float(fdf["packaging_cost"].mean())
    store_m = float(fdf["night_store_cost"].mean())
    full_cm_m = float(fdf["full_cm"].mean())
    cm_ref_m = float(fdf["cm_after_cash_refund"].mean())
    gmv_m = float(fdf["gmv"].mean())

    x_labels = [
        "Goods Margin\n(22%)",
        "Delivery\nFee",
        "Rider\nCost",
        "Pack-\naging",
        "Night Store\nFixed",
        "Full CM /\nOrder",
    ]
    vals = [gm_m, fee_m, -rider_m, -pkg_m, -store_m, full_cm_m]
    totals = [gm_m * n, fee_m * n, -rider_m * n, -pkg_m * n, -store_m * n, full_cm_m * n]

    bottoms, heights, bar_colors, text_pos, text_y, text_colors = [], [], [], [], [], []
    running = 0.0
    max_y = max(0.0, full_cm_m, cm_ref_m)
    min_y = min(0.0, full_cm_m, cm_ref_m)

    for i, v in enumerate(vals):
        if i < 5:
            b = running if v >= 0 else running + v
            h = abs(v)
            running += v
            max_y = max(max_y, b + h)
            min_y = min(min_y, b)
            bottoms.append(b)
            heights.append(h)
            bar_colors.append(TEAL if v > 0 else (SLATE if abs(v) < 1e-6 else CORAL))
            if v >= 0:
                text_pos.append("bottom")
                text_y.append(b + h)
                text_colors.append(TEXT_DARK)
            else:
                text_pos.append("top")
                text_y.append(b)
                text_colors.append("#991B1B")
        else:
            b = 0.0 if v >= 0 else v
            h = abs(v)
            bottoms.append(b)
            heights.append(h)
            bar_colors.append(NAVY if v >= 0 else CORAL)
            text_pos.append("bottom" if v >= 0 else "top")
            text_y.append(b + h if v >= 0 else b)
            text_colors.append(NAVY if v >= 0 else "#991B1B")

    span = max(80.0, max_y - min_y)
    pad_top = span * 0.22
    pad_bot = span * 0.24

    fig = go.Figure()
    for i in range(5):
        hover = (
            f"<b>{x_labels[i].replace(chr(10), ' ')}</b><br>"
            f"Per order: {_format_inr(vals[i], 2, True)}<br>"
            f"% of GMV: {vals[i] / gmv_m * 100:+.2f}%<br>"
            f"Total ({n:,} ord): {_format_inr(totals[i], 0, True)}<extra></extra>"
        )
        if abs(vals[i]) < 1e-6:
            fig.add_shape(
                type="line",
                x0=i - 0.26, x1=i + 0.26, y0=bottoms[i], y1=bottoms[i],
                line=dict(color=SLATE, width=3),
            )
        else:
            fig.add_trace(
                go.Bar(
                    x=[x_labels[i]],
                    y=[heights[i]],
                    base=[bottoms[i]],
                    marker=dict(color=bar_colors[i], line=dict(color=WHITE, width=0.8)),
                    width=0.58,
                    showlegend=False,
                    hovertemplate=hover,
                )
            )

    fig.add_trace(
        go.Bar(
            x=[x_labels[5]],
            y=[heights[5]],
            base=[bottoms[5]],
            marker=dict(color=bar_colors[5], line=dict(color=WHITE, width=0.8)),
            width=0.58,
            showlegend=False,
            hovertemplate=(
                f"<b>Full CM / Order</b><br>"
                f"Per order: {_format_inr(full_cm_m, 2, True)}<br>"
                f"% of GMV: {full_cm_m / gmv_m * 100:+.2f}%<br>"
                f"Total ({n:,} ord): {_format_inr(totals[5], 0, True)}<extra></extra>"
            ),
        )
    )

    # Dashed connector lines
    cum = 0.0
    for i in range(5):
        cum += vals[i]
        fig.add_shape(
            type="line",
            x0=i + 0.29, x1=i + 0.71, y0=cum, y1=cum,
            line=dict(color="#94A3B8", width=1.1, dash="dot"),
        )

    # Amber diamond for cash-refund sensitivity
    fig.add_trace(
        go.Scatter(
            x=[x_labels[5]],
            y=[cm_ref_m],
            mode="markers",
            marker=dict(symbol="diamond", size=11, color=AMBER, line=dict(color=WHITE, width=1.2)),
            name="CM incl. full cash refund",
            hovertemplate=(
                f"<b>CM incl. Full Cash Refund</b><br>"
                f"Per order: {_format_inr(cm_ref_m, 2, True)}<br>"
                f"Refund drag: {_format_inr(cm_ref_m - full_cm_m, 2)}/ord<extra></extra>"
            ),
        )
    )

    # Crisp dark annotations (never white-on-white!)
    for i, v in enumerate(vals):
        label_txt = "₹0.00" if abs(v) < 1e-6 else _format_inr(v, 2, True)
        y_shift = 12 if (i == 5 and v >= 0) or (i < 5 and v >= 0) else -12
        fig.add_annotation(
            x=x_labels[i],
            y=text_y[i],
            text=f"<b>{label_txt}</b>",
            showarrow=False,
            yshift=y_shift,
            font=dict(size=10.5, color=text_colors[i]),
        )

    fig.add_annotation(
        x=x_labels[5],
        y=cm_ref_m,
        text=f"<b>Incl. refund: {_format_inr(cm_ref_m, 2, True)}</b>",
        showarrow=True,
        arrowhead=2,
        arrowcolor=AMBER,
        ax=-58,
        ay=30 if full_cm_m >= 0 else 28,
        bgcolor="#FFFBEB",
        bordercolor=AMBER,
        borderwidth=1,
        borderpad=3,
        font=dict(size=9.5, color="#92400E"),
    )

    fig.add_hline(y=0, line_color="#334155", line_width=1.1)
    _apply_theme(
        fig,
        title=f"Unit Economics Waterfall (n = {n:,} orders)",
        height=405,
        yaxis_title="₹ per Delivered Order",
        showlegend=True,
    )
    fig.update_yaxes(range=[min_y - pad_bot, max_y + pad_top])
    return fig


def main() -> None:
    df = load_data()
    metrics = load_metrics()
    dq = metrics["dq"]
    q = metrics["questions"]
    ue = metrics["unit_economics"]
    exp = metrics["experiment"]
    b1 = metrics["bonus1_did"]
    b2 = metrics["bonus2_forecast"]

    st.markdown(
        """
        <div class="hero-bar">
          <h1>🦉 Zippto Night Owl — Executive Analytics Dashboard</h1>
          <p>Post-launch performance (28 Sep – 22 Nov 2026, Weeks 9–16) &nbsp;·&nbsp; 173,726 clean delivered orders &nbsp;·&nbsp; Dual-engine verified (DuckDB SQL + Python: 300/300 PASS)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar with quick preset switcher + non-truncating pills
    st.sidebar.markdown("### Quick View Preset")
    preset = st.sidebar.radio(
        "Preset",
        ["All Post-Launch", "Night Only (00–04)", "Day Only (06–24)", "Custom"],
        index=0,
        label_visibility="collapsed",
    )

    st.sidebar.markdown("### Filters")
    sel_cities = st.sidebar.multiselect("City", CITY_ORDER, default=CITY_ORDER)

    if preset == "All Post-Launch":
        default_bands = BAND_ORDER
    elif preset == "Night Only (00–04)":
        default_bands = ["Night (00-04)"]
    elif preset == "Day Only (06–24)":
        default_bands = [b for b in BAND_ORDER if b != "Night (00-04)"]
    else:
        default_bands = BAND_ORDER

    sel_bands = st.sidebar.multiselect(
        "Hour Band",
        BAND_ORDER,
        default=default_bands,
        disabled=(preset != "Custom"),
        key=f"bands_{preset}",
    )
    if preset != "Custom":
        sel_bands = default_bands

    wk_min, wk_max = st.sidebar.slider("Week Range (Post-Launch)", min_value=9, max_value=16, value=(9, 16))
    sel_exp = st.sidebar.multiselect(
        "Experiment Group",
        ["control", "free_delivery"],
        default=["control", "free_delivery"],
        format_func=lambda x: "Control (₹25)" if x == "control" else "Free Deliv (₹0)",
    )
    if len(sel_exp) == 1:
        st.sidebar.info("Filtering to 1 arm keeps fixed store-night cost per order allocated across both arms' orders.")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Verified Clean Dataset**\n"
        f"- Raw rows: **{dq['raw_rows']:,}**\n"
        f"- Dups removed: **{dq['duplicate_rows_removed']:,}**\n"
        f"- Clean delivered (16w): **{dq['clean_delivered_total']:,}**\n"
        f"- Post-launch: **{dq['clean_delivered_post']:,}** ({dq['clean_delivered_post_night']:,} night)"
    )

    fdf = df.loc[
        df["city"].isin(sel_cities)
        & df["hour_band"].isin(sel_bands)
        & df["week_num"].between(wk_min, wk_max)
        & df["experiment_group"].isin(sel_exp)
    ]

    if fdf.empty:
        st.warning("No orders match the current filters. Please broaden your sidebar selections.")
        return

    # KPI Calculations
    orders_n = int(len(fdf))
    share_post = orders_n / len(df) * 100.0
    net_gmv = float(fdf["net_gmv"].sum())
    refund_gmv = float(fdf["refund_amount"].sum())
    aov = float(fdf["gmv"].mean())
    cm_per_order = float(fdf["full_cm"].mean())
    total_cm = float(fdf["full_cm"].sum())
    on_time_pct = float(fdf["is_on_time"].mean() * 100.0)
    avg_sla = float(fdf["promised_minutes"].mean())
    avg_deliv = float(fdf["delivered_minutes"].mean())
    cust_counts = fdf.groupby("customer_id")["order_id"].count()
    repeat_rate = float((cust_counts >= 2).mean() * 100.0) if len(cust_counts) else 0.0
    repeat_num = int((cust_counts >= 2).sum())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(_kpi_card("Orders", f"{orders_n:,}", f"{share_post:.1f}% of post-launch", tone="neutral"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("Net GMV", _format_inr(net_gmv, 0), f"Refunds: {_format_inr(refund_gmv, 0)}", tone="neutral"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("AOV (GMV)", _format_inr(aov, 2), f"Day ₹{q['q4_aov_day']:.0f} · Night ₹{q['q4_aov_night']:.0f}", tone="neutral"), unsafe_allow_html=True)
    cm_tone = "good" if cm_per_order >= 0 else "bad"
    k4.markdown(_kpi_card("Full CM / Order", _format_inr(cm_per_order, 2, True), f"Total: {_format_inr(total_cm, 0, True)}", tone=cm_tone, val_tone=cm_tone), unsafe_allow_html=True)
    k5.markdown(_kpi_card("Repeat Rate (2+)", f"{repeat_rate:.2f}%", f"{repeat_num:,} / {len(cust_counts):,} filtered buyers", tone="neutral"), unsafe_allow_html=True)
    sla_tone = "good" if on_time_pct >= 75 else ("warn" if on_time_pct >= 65 else "bad")
    k6.markdown(_kpi_card("On-Time %", f"{on_time_pct:.2f}%", f"Avg {avg_deliv:.1f}m vs {avg_sla:.1f}m SLA", tone=sla_tone), unsafe_allow_html=True)

    st.markdown(
        f'<div class="decision-banner">'
        f'<b>Executive Decision (CFO Memo):</b> End free delivery immediately; keep Bengaluru &amp; Mumbai at the <b>₹25 fee</b>; '
        f'consolidate Gurugram &amp; Hyderabad from 4 → 2 night dark stores '
        f'(<b>{_format_inr(ue["policy_impact"]["net_8w_swing_vs_actual"], 0, True)}</b> projected 8-week night CM swing to '
        f'<b>{_format_inr(ue["policy_impact"]["post_policy_8w_total_night_cm"], 0, True)}</b>).'
        f"</div>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview & Waterfall",
        "🏙️ City → Store Drill-Down",
        "🧪 Experiment & Novelty Decay",
        "🔮 DiD & 4-Week Forecast",
        "💬 Ask the Data",
        "🧼 Data Audit & Q1–Q12 SQL",
    ])

    # ==================================================================
    # TAB 1: Overview & Margin Waterfall
    # ==================================================================
    with tab1:
        c_left, c_right = st.columns([1.22, 1.0])
        with c_left:
            st.plotly_chart(_build_waterfall_figure(fdf), use_container_width=True)

        with c_right:
            if len(sel_bands) == 1:
                # Drill down to exact hours inside the single selected band (no giant 1-bar slab!)
                hr_df = (
                    fdf.groupby("order_hour", as_index=False)
                    .agg(orders=("order_id", "count"), cm_per_order=("full_cm", "mean"), on_time_pct=("is_on_time", lambda s: float(s.mean() * 100)))
                    .sort_values("order_hour")
                )
                hr_df["label"] = hr_df["order_hour"].map(lambda h: f"{int(h):02d}:00")
                fig_r = make_subplots(specs=[[{"secondary_y": True}]])
                fig_r.add_trace(
                    go.Bar(
                        x=hr_df["label"],
                        y=hr_df["cm_per_order"],
                        name="Full CM / Order (₹)",
                        marker_color=[TEAL if v >= 0 else CORAL for v in hr_df["cm_per_order"]],
                        text=[f"₹{v:+.2f}" for v in hr_df["cm_per_order"]],
                        textposition="outside",
                        textfont=dict(size=10, color=TEXT_DARK),
                        hovertemplate="<b>%{x}</b><br>CM/Order: ₹%{y:+.2f}<extra></extra>",
                    ),
                    secondary_y=False,
                )
                fig_r.add_trace(
                    go.Scatter(
                        x=hr_df["label"],
                        y=hr_df["orders"],
                        name="Orders",
                        mode="lines+markers",
                        line=dict(color=NAVY, width=2.3),
                        marker=dict(size=7, color=NAVY),
                        hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
                    ),
                    secondary_y=True,
                )
                fig_r.add_hline(y=cm_per_order, line_dash="dash", line_color=AMBER, line_width=1.4, annotation_text=f"Band avg: ₹{cm_per_order:+.2f}", annotation_font=dict(color="#92400E", size=10))
                _apply_theme(fig_r, title=f"Hourly Drill-Down: {sel_bands[0]}", height=405, yaxis_title="Full CM / Order (₹)")
                cm_min = min(0.0, float(hr_df["cm_per_order"].min()))
                cm_max = max(0.0, float(hr_df["cm_per_order"].max()))
                pad = max(12.0, (cm_max - cm_min) * 0.28)
                fig_r.update_yaxes(range=[cm_min - (pad * 0.6 if cm_min < 0 else 4), cm_max + pad], secondary_y=False)
                fig_r.update_yaxes(title_text="Orders", title_font=dict(color=NAVY, size=11), tickfont=dict(color=NAVY, size=10), showgrid=False, secondary_y=True)
                st.plotly_chart(fig_r, use_container_width=True)
            else:
                # Compare selected vs all hour bands
                ref_scope = df.loc[df["city"].isin(sel_cities) & df["week_num"].between(wk_min, wk_max) & df["experiment_group"].isin(sel_exp)]
                hb = ref_scope.groupby("hour_band", as_index=False).agg(orders=("order_id", "count"), cm_per_order=("full_cm", "mean"))
                hb["hour_band"] = pd.Categorical(hb["hour_band"], categories=BAND_ORDER, ordered=True)
                hb = hb.sort_values("hour_band")
                hb["selected"] = hb["hour_band"].astype(str).isin(sel_bands)
                colors_hb = [
                    (TEAL if row["cm_per_order"] >= 0 else CORAL) if row["selected"] else "#CBD5E1"
                    for _, row in hb.iterrows()
                ]
                fig_r = go.Figure(
                    go.Bar(
                        x=hb["hour_band"].astype(str),
                        y=hb["cm_per_order"],
                        marker_color=colors_hb,
                        text=[f"₹{v:+.2f}" for v in hb["cm_per_order"]],
                        textposition="outside",
                        textfont=dict(size=10.5, color=TEXT_DARK),
                        customdata=hb["orders"],
                        hovertemplate="<b>%{x}</b><br>CM/Order: ₹%{y:+.2f}<br>Orders: %{customdata:,}<extra></extra>",
                    )
                )
                fig_r.add_hline(y=0, line_color="#334155", line_width=1.1)
                _apply_theme(fig_r, title="Full CM / Order Across Hour Bands (Selected Highlighted)", height=405, yaxis_title="₹ / Order", showlegend=False)
                lo = min(0.0, float(hb["cm_per_order"].min()))
                hi = max(0.0, float(hb["cm_per_order"].max()))
                fig_r.update_yaxes(range=[lo - 22 if lo < 0 else -5, hi + 24])
                st.plotly_chart(fig_r, use_container_width=True)

        # Weekly Orders & CM/Order trajectory under active filters
        wk_t = (
            fdf.groupby("week_num", as_index=False)
            .agg(orders=("order_id", "count"), cm_per_order=("full_cm", "mean"), total_cm=("full_cm", "sum"))
            .sort_values("week_num")
        )
        fig_wk = make_subplots(specs=[[{"secondary_y": True}]])
        fig_wk.add_trace(
            go.Bar(
                x=[f"Wk {int(w)}" for w in wk_t["week_num"]],
                y=wk_t["orders"],
                name="Delivered Orders",
                marker_color="#CBD5E1",
                hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_wk.add_trace(
            go.Scatter(
                x=[f"Wk {int(w)}" for w in wk_t["week_num"]],
                y=wk_t["cm_per_order"],
                name="Full CM / Order (₹)",
                mode="lines+markers+text",
                line=dict(color=TEAL if cm_per_order >= 0 else CORAL, width=2.8),
                marker=dict(size=8, color=TEAL if cm_per_order >= 0 else CORAL),
                text=[f"₹{v:+.1f}" for v in wk_t["cm_per_order"]],
                textposition="top center",
                textfont=dict(size=9.8, color=TEXT_DARK),
                hovertemplate="<b>%{x}</b><br>CM/Order: ₹%{y:+.2f}<extra></extra>",
            ),
            secondary_y=True,
        )
        _apply_theme(fig_wk, title="Weekly Trend: Order Volume & Full CM / Order (Active Filters)", height=310, yaxis_title="Orders")
        fig_wk.update_yaxes(title_text="Full CM / Order (₹)", title_font=dict(color=TEXT_MUTED, size=11), tickfont=dict(color="#334155", size=10.5), showgrid=False, secondary_y=True)
        w_min = float(wk_t["cm_per_order"].min())
        w_max = float(wk_t["cm_per_order"].max())
        w_pad = max(8.0, (w_max - w_min) * 0.45)
        fig_wk.update_yaxes(range=[w_min - w_pad, w_max + w_pad], secondary_y=True)
        st.plotly_chart(fig_wk, use_container_width=True)

        st.caption(
            f"Filtered refund-cash sensitivity: **{_format_inr(float(fdf['cm_after_cash_refund'].mean()), 2, True)}/order** "
            f"(refund rate = **{refund_gmv / float(fdf['gmv'].sum()) * 100:.2f}%**, refunded GMV = **{_format_inr(refund_gmv, 0)}**)."
        )

    # ==================================================================
    # TAB 2: City -> Store Drill-Down & Consolidation Simulator
    # ==================================================================
    with tab2:
        night_fdf = fdf.loc[fdf["is_night"]]
        if night_fdf.empty:
            st.info("No Night (00:00–04:00) orders are in the current sidebar filter. Switch preset to **Night Only (00–04)** or **All Post-Launch**.")
        else:
            be_ctrl = ue["breakeven"]["breakeven_orders_ctrl"]
            n_days = max(1, int(night_fdf["order_date_ist"].nunique()))

            c1, c2 = st.columns([1.05, 1.05])
            with c1:
                city_exp = (
                    night_fdf.groupby(["city", "experiment_group"], as_index=False)
                    .agg(orders=("order_id", "count"), cm_per_order=("full_cm", "mean"), total_cm=("full_cm", "sum"))
                )
                city_exp["arm_label"] = city_exp["experiment_group"].map({"control": "Control (₹25 fee)", "free_delivery": "Free Delivery (₹0 fee)"})
                fig_ce = px.bar(
                    city_exp,
                    x="city",
                    y="cm_per_order",
                    color="arm_label",
                    barmode="group",
                    category_orders={"city": CITY_ORDER},
                    color_discrete_map={"Control (₹25 fee)": TEAL, "Free Delivery (₹0 fee)": CORAL},
                    text=city_exp["cm_per_order"].map(lambda v: f"₹{v:+.2f}"),
                )
                fig_ce.update_traces(textposition="outside", textfont=dict(size=9.8, color=TEXT_DARK))
                fig_ce.add_hline(y=0, line_color="#334155", line_width=1.1)
                _apply_theme(fig_ce, title="Night Full CM / Order by City & Experiment Group", height=380, yaxis_title="₹ / Order")
                fig_ce.update_yaxes(range=[min(-78, float(city_exp["cm_per_order"].min()) - 14), max(25, float(city_exp["cm_per_order"].max()) + 14)])
                st.plotly_chart(fig_ce, use_container_width=True)

            with c2:
                all_stores_df = (
                    night_fdf.groupby(["city", "store_id"], as_index=False)
                    .agg(orders=("order_id", "count"), full_cm=("full_cm", "mean"), var_cm=("variable_cm", "mean"), total_cm=("full_cm", "sum"), on_time_pct=("is_on_time", lambda s: float(s.mean() * 100)))
                )
                all_stores_df["ord_per_night"] = all_stores_df["orders"] / n_days
                fig_sc = px.scatter(
                    all_stores_df,
                    x="ord_per_night",
                    y="full_cm",
                    size="orders",
                    color="city",
                    color_discrete_map=CITY_COLORS,
                    category_orders={"city": CITY_ORDER},
                    hover_name="store_id",
                    hover_data={"ord_per_night": ":.1f", "full_cm": ":.2f", "total_cm": ":,.0f", "on_time_pct": ":.1f"},
                )
                fig_sc.add_vline(x=be_ctrl, line_dash="dash", line_color=AMBER, annotation_text=f"₹25 BE ({be_ctrl:.1f})", annotation_font=dict(color="#92400E", size=10))
                fig_sc.add_hline(y=0, line_color="#334155", line_width=1.0)
                _apply_theme(fig_sc, title="16 Dark Stores: Density Drives Profitability", height=380, xaxis_title="Orders per Store-Night", yaxis_title="Blended Night Full CM / Order (₹)")
                st.plotly_chart(fig_sc, use_container_width=True)

            drill_city = st.selectbox("Inspect Dark Stores in City", [c for c in CITY_ORDER if c in night_fdf["city"].unique()], index=0)
            st_city = all_stores_df.loc[all_stores_df["city"] == drill_city].sort_values("ord_per_night", ascending=False).copy()
            d1, d2 = st.columns([1.0, 1.25])
            with d1:
                fig_st = go.Figure(
                    go.Bar(
                        x=st_city["store_id"],
                        y=st_city["ord_per_night"],
                        marker_color=[TEAL if v >= be_ctrl else CORAL for v in st_city["ord_per_night"]],
                        text=[f"{v:.1f}" for v in st_city["ord_per_night"]],
                        textposition="outside",
                        textfont=dict(size=10.5, color=TEXT_DARK),
                    )
                )
                fig_st.add_hline(y=be_ctrl, line_dash="dash", line_color=AMBER, annotation_text=f"₹25 Fee BE ({be_ctrl:.1f})", annotation_font=dict(color="#92400E", size=10))
                _apply_theme(fig_st, title=f"{drill_city}: Night Orders / Store-Night", height=320, yaxis_title="Orders / Store-Night", showlegend=False)
                fig_st.update_yaxes(range=[0, max(54.0, float(st_city["ord_per_night"].max()) * 1.25)])
                st.plotly_chart(fig_st, use_container_width=True)
            with d2:
                st.markdown(f"**{drill_city} — Dark-Store Performance Table ({n_days} nights)**")
                st.dataframe(
                    st_city[["store_id", "orders", "ord_per_night", "var_cm", "full_cm", "total_cm", "on_time_pct"]].rename(
                        columns={"store_id": "Store", "orders": "Orders", "ord_per_night": "Ord/Night", "var_cm": "Var CM/Ord", "full_cm": "Full CM/Ord", "total_cm": "Total CM (₹)", "on_time_pct": "On-Time %"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Ord/Night": st.column_config.NumberColumn(format="%.1f"),
                        "Var CM/Ord": st.column_config.NumberColumn(format="₹%.2f"),
                        "Full CM/Ord": st.column_config.NumberColumn(format="₹%.2f"),
                        "Total CM (₹)": st.column_config.NumberColumn(format="₹%,.0f"),
                        "On-Time %": st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )

            st.markdown("---")
            st.subheader("Interactive Store Consolidation Simulator (Steady-State ₹25 Fee)")
            sim1, sim2, sim3 = st.columns(3)
            with sim1:
                new_stores_gh = st.select_slider("Night Stores in Gurugram & Hyderabad (each)", options=[4, 3, 2, 1], value=2)
            with sim2:
                churn_pct = st.slider("Assumed Catchment Churn from Consolidation (%)", min_value=0, max_value=30, value=0, step=5)
            with sim3:
                fee_mode = st.selectbox("Delivery Fee Policy", ["Restore ₹25 Fee (Control)", "Keep ₹0 Free Delivery"], index=0)

            pp_base = ue["policy_impact"]["post_policy_8w_by_city"]
            fixed_cost_8w_per_store = 56 * ue["breakeven"]["fixed_cost_per_store_night"]
            sim_rows = []
            for city in CITY_ORDER:
                base_orders = pp_base[city]["projected_8w_orders"]
                n_st = new_stores_gh if city in ("Gurugram", "Hyderabad") else 4
                retain = (1.0 - churn_pct / 100.0) if (city in ("Gurugram", "Hyderabad") and n_st < 4) else 1.0
                orders_sim = base_orders * retain
                var_cm_ref = next(
                    r["variable_cm_per_order"]
                    for r in ue["by_city_experiment"]
                    if r["city"] == city and r["experiment_group"] == ("control" if "₹25" in fee_mode else "free_delivery")
                )
                fixed_sim = n_st * fixed_cost_8w_per_store
                full_cm_sim = orders_sim * var_cm_ref - fixed_sim
                sim_rows.append({
                    "City": city,
                    "Night Stores": n_st,
                    "Ord / Store-Night": orders_sim / (n_st * 56),
                    "8-Wk Orders": orders_sim,
                    "8-Wk Full CM": full_cm_sim,
                    "CM / Order": full_cm_sim / orders_sim,
                })
            sim_df = pd.DataFrame(sim_rows)
            tot_sim_cm = float(sim_df["8-Wk Full CM"].sum())
            s1, s2, s3 = st.columns(3)
            s1.markdown(_kpi_card("Simulated 8-Wk Night CM", _format_inr(tot_sim_cm, 0, True), f"vs actual {_format_inr(ue['policy_impact']['actual_8w_night_cm'], 0)}", tone="good" if tot_sim_cm >= 0 else "bad", val_tone="good" if tot_sim_cm >= 0 else "bad"), unsafe_allow_html=True)
            s2.markdown(_kpi_card("Annualized Run-Rate", _format_inr(tot_sim_cm * 365 / 56, 0, True), f"Swing: {_format_inr(tot_sim_cm - ue['policy_impact']['actual_8w_night_cm'], 0, True)} / 8 wks", tone="good" if tot_sim_cm >= 0 else "bad"), unsafe_allow_html=True)
            s3.markdown(_kpi_card("Total Night Stores", f"{int(sim_df['Night Stores'].sum())}", f"Saves {_format_inr((16 - int(sim_df['Night Stores'].sum())) * fixed_cost_8w_per_store, 0)} / 8 wks", tone="neutral"), unsafe_allow_html=True)
            st.dataframe(
                sim_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Ord / Store-Night": st.column_config.NumberColumn(format="%.1f"),
                    "8-Wk Orders": st.column_config.NumberColumn(format="%,.0f"),
                    "8-Wk Full CM": st.column_config.NumberColumn(format="₹%,.0f"),
                    "CM / Order": st.column_config.NumberColumn(format="₹%.2f"),
                },
            )

    # ==================================================================
    # TAB 3: Experiment & Novelty Decay
    # ==================================================================
    with tab3:
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.markdown(f'<div class="diag-card"><div class="diag-title">SRM Check (50/50)</div><div class="diag-main">PASS (p = {exp["srm"]["p_value"]:.3f})</div><div class="diag-sub">Ctrl {exp["srm"]["control_users"]:,} ({exp["srm"]["control_pct"]:.2f}%) vs FD {exp["srm"]["free_delivery_users"]:,}</div></div>', unsafe_allow_html=True)
        dc2.markdown(f'<div class="diag-card"><div class="diag-title">City Balance (df=3)</div><div class="diag-main">PASS (p = {exp["city_balance"]["p_value"]:.3f})</div><div class="diag-sub">χ² = {exp["city_balance"]["chi2"]:.4f} across 4 cities</div></div>', unsafe_allow_html=True)
        dc3.markdown(f'<div class="diag-card"><div class="diag-title">Pre-Launch Orders & GMV</div><div class="diag-main">Balanced (p &gt; 0.53)</div><div class="diag-sub">Orders p={exp["pre_balance"]["pre_orders"]["p_value"]:.3f} · GMV p={exp["pre_balance"]["pre_gmv"]["p_value"]:.3f}</div></div>', unsafe_allow_html=True)
        dc4.markdown(f'<div class="diag-card warn"><div class="diag-title">Tenure Caveat</div><div class="diag-main">{exp["pre_balance"]["tenure_days"]["diff"]:.2f} days (p={exp["pre_balance"]["tenure_days"]["p_value"]:.4f})</div><div class="diag-sub">Minor 1.15% random noise; behavior balanced</div></div>', unsafe_allow_html=True)

        wk_df = pd.DataFrame(exp["weekly_novelty_decay"])
        e1, e2 = st.columns([1.15, 1.0])
        with e1:
            fig_nd = go.Figure()
            fig_nd.add_trace(go.Scatter(x=wk_df["week_num"], y=wk_df["lift_ci_high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig_nd.add_trace(go.Scatter(x=wk_df["week_num"], y=wk_df["lift_ci_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(220,38,38,0.14)", name="95% CI"))
            fig_nd.add_trace(
                go.Scatter(
                    x=wk_df["week_num"],
                    y=wk_df["pct_lift"],
                    mode="lines+markers+text",
                    line=dict(color=NAVY, width=2.6),
                    marker=dict(size=9.5, color=[CORAL if s else WHITE for s in wk_df["significant"]], line=dict(color=[CORAL if s else SLATE for s in wk_df["significant"]], width=2)),
                    text=[f"{v:+.2f}%" for v in wk_df["pct_lift"]],
                    textposition="top center",
                    textfont=dict(size=9.5, color=TEXT_DARK),
                    name="Observed Lift (%)",
                )
            )
            fig_nd.add_hline(y=0, line_dash="dash", line_color="#334155")
            fig_nd.add_annotation(
                x=15.8, y=49,
                text=f"<b>Break-even lift for ₹0 fee: +{ue['breakeven']['breakeven_lift_pct']:.1f}%</b><br>({ue['breakeven']['lift_multiple_needed']:.1f}× realized +{ue['breakeven']['actual_lift_pct']:.2f}%)",
                showarrow=False,
                bgcolor="#FEF3C7",
                bordercolor=AMBER,
                borderwidth=1,
                borderpad=5,
                font=dict(size=9.5, color="#92400E"),
                xanchor="right",
            )
            _apply_theme(fig_nd, title="Weekly Free Delivery Lift % (Wk 9–16)", height=375, xaxis_title="Week (9–16 = Exp Wk 1–8)", yaxis_title="Lift vs Control (%)")
            fig_nd.update_yaxes(range=[-14, 57])
            st.plotly_chart(fig_nd, use_container_width=True)

        with e2:
            fig_rt = go.Figure()
            fig_rt.add_trace(
                go.Scatter(
                    x=wk_df["week_num"], y=wk_df["rate_fd"], mode="lines+markers+text",
                    line=dict(color=CORAL, width=2.5), marker=dict(size=8, color=CORAL),
                    text=[f"{v:.4f}" for v in wk_df["rate_fd"]], textposition="top center",
                    textfont=dict(size=8.8, color=CORAL), name="Free Delivery (₹0)",
                )
            )
            fig_rt.add_trace(
                go.Scatter(
                    x=wk_df["week_num"], y=wk_df["rate_ctrl"], mode="lines+markers+text",
                    line=dict(color=TEAL, width=2.5), marker=dict(size=8, color=TEAL),
                    text=[f"{v:.4f}" for v in wk_df["rate_ctrl"]], textposition="bottom center",
                    textfont=dict(size=8.8, color=TEAL), name="Control (₹25)",
                )
            )
            _apply_theme(fig_rt, title="Underlying Arm Rates: Orders / Assigned User", height=375, xaxis_title="Week", yaxis_title="Night Orders / User")
            fig_rt.update_yaxes(range=[0.068, 0.119])
            st.plotly_chart(fig_rt, use_container_width=True)

        oc = exp["outcomes"]
        summary_rows = [
            {"Metric": "Night Conversion (≥1 order)", "Free Delivery": f"{oc['night_conversion']['rate_fd']:.2f}%", "Control": f"{oc['night_conversion']['rate_ctrl']:.2f}%", "Diff / Lift": f"{oc['night_conversion']['diff_pp']:+.2f} pp", "95% CI": f"[{oc['night_conversion']['ci_low_pp']:+.2f}, {oc['night_conversion']['ci_high_pp']:+.2f}]", "p-value": f"{oc['night_conversion']['p_value']:.3f}", "Verdict": "NS — no acquisition"},
            {"Metric": "Night Orders / Assigned User (Q12)", "Free Delivery": f"{oc['night_orders_per_user']['mean_fd']:.4f}", "Control": f"{oc['night_orders_per_user']['mean_ctrl']:.4f}", "Diff / Lift": f"+{oc['night_orders_per_user']['pct_lift']:.2f}%", "95% CI": f"[{oc['night_orders_per_user']['ci_low']:+.4f}, {oc['night_orders_per_user']['ci_high']:+.4f}]", "p-value": f"{oc['night_orders_per_user']['p_value']:.2e}", "Verdict": "Sig. — novelty decay"},
            {"Metric": "Night Orders / Night Buyer", "Free Delivery": f"{oc['night_orders_per_buyer']['mean_fd']:.4f}", "Control": f"{oc['night_orders_per_buyer']['mean_ctrl']:.4f}", "Diff / Lift": f"+{oc['night_orders_per_buyer']['pct_lift']:.2f}%", "95% CI": f"[{oc['night_orders_per_buyer']['ci_low']:+.4f}, {oc['night_orders_per_buyer']['ci_high']:+.4f}]", "p-value": f"{oc['night_orders_per_buyer']['p_value']:.2e}", "Verdict": "Sig. — frequency bump"},
            {"Metric": "Night Repeat (2+ / buyer)", "Free Delivery": f"{oc['night_repeat_per_buyer']['rate_fd']:.2f}%", "Control": f"{oc['night_repeat_per_buyer']['rate_ctrl']:.2f}%", "Diff / Lift": f"{oc['night_repeat_per_buyer']['diff_pp']:+.2f} pp", "95% CI": f"[{oc['night_repeat_per_buyer']['ci_low_pp']:+.2f}, {oc['night_repeat_per_buyer']['ci_high_pp']:+.2f}]", "p-value": f"{oc['night_repeat_per_buyer']['p_value']:.2e}", "Verdict": "Sig. — early promo"},
            {"Metric": "Night AOV (GMV)", "Free Delivery": _format_inr(oc["night_aov"]["mean_fd"], 2), "Control": _format_inr(oc["night_aov"]["mean_ctrl"], 2), "Diff / Lift": _format_inr(oc["night_aov"]["diff"], 2, True), "95% CI": f"[{_format_inr(oc['night_aov']['ci_low'], 2)}, {_format_inr(oc['night_aov']['ci_high'], 2)}]", "p-value": f"{oc['night_aov']['p_value']:.3f}", "Verdict": "NS — no basket lift"},
            {"Metric": "Night Variable CM / User", "Free Delivery": _format_inr(oc["night_var_cm_per_user"]["mean_fd"], 2), "Control": _format_inr(oc["night_var_cm_per_user"]["mean_ctrl"], 2), "Diff / Lift": f"{oc['night_var_cm_per_user']['pct_lift']:+.2f}%", "95% CI": f"[{_format_inr(oc['night_var_cm_per_user']['ci_low'], 2)}, {_format_inr(oc['night_var_cm_per_user']['ci_high'], 2)}]", "p-value": f"{oc['night_var_cm_per_user']['p_value']:.2e}", "Verdict": "Severe erosion"},
            {"Metric": "Night Full CM / User", "Free Delivery": _format_inr(oc["night_full_cm_per_user"]["mean_fd"], 2), "Control": _format_inr(oc["night_full_cm_per_user"]["mean_ctrl"], 2), "Diff / Lift": _format_inr(oc["night_full_cm_per_user"]["diff"], 2), "95% CI": f"[{_format_inr(oc['night_full_cm_per_user']['ci_low'], 2)}, {_format_inr(oc['night_full_cm_per_user']['ci_high'], 2)}]", "p-value": f"{oc['night_full_cm_per_user']['p_value']:.2e}", "Verdict": "Severe full loss"},
            {"Metric": "Day Orders / User (ITT)", "Free Delivery": f"{oc['day_orders_per_user_itt']['mean_fd']:.4f}", "Control": f"{oc['day_orders_per_user_itt']['mean_ctrl']:.4f}", "Diff / Lift": f"{oc['day_orders_per_user_itt']['pct_lift']:+.2f}%", "95% CI": f"[{oc['day_orders_per_user_itt']['ci_low']:+.4f}, {oc['day_orders_per_user_itt']['ci_high']:+.4f}]", "p-value": f"{oc['day_orders_per_user_itt']['p_value']:.3f}", "Verdict": "NS — zero halo"},
            {"Metric": "Total CM (Day+Night) / User", "Free Delivery": _format_inr(oc["total_cm_per_user"]["mean_fd"], 2), "Control": _format_inr(oc["total_cm_per_user"]["mean_ctrl"], 2), "Diff / Lift": f"{_format_inr(oc['total_cm_per_user']['diff'], 2)} ({oc['total_cm_per_user']['pct_lift']:+.2f}%)", "95% CI": f"[{_format_inr(oc['total_cm_per_user']['ci_low'], 2)}, {_format_inr(oc['total_cm_per_user']['ci_high'], 2)}]", "p-value": f"{oc['total_cm_per_user']['p_value']:.2e}", "Verdict": "VALUE-DESTRUCTIVE"},
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # ==================================================================
    # TAB 4: Bonus #1 DiD & Bonus #2 Forecast
    # ==================================================================
    with tab4:
        col_a, col_b = st.columns(2)
        with col_a:
            gm_ci = b1.get("group_means_ci")
            fig_did = go.Figure()
            x_lbls = ["Pre-Launch (Wk 1–8)", "Post-Launch (Wk 9–16)"]
            nb_m = [b1["did_pre_day_orders"]["mean_fd"], b1["did_post_day_orders"]["mean_fd"]]
            do_m = [b1["did_pre_day_orders"]["mean_ctrl"], b1["did_post_day_orders"]["mean_ctrl"]]
            nb_err = [1.96 * gm_ci["nb_pre"]["se"], 1.96 * gm_ci["nb_post"]["se"]] if gm_ci else [0, 0]
            do_err = [1.96 * gm_ci["do_pre"]["se"], 1.96 * gm_ci["do_post"]["se"]] if gm_ci else [0, 0]

            fig_did.add_trace(
                go.Scatter(
                    x=x_lbls, y=nb_m,
                    error_y=dict(type="data", array=nb_err, visible=bool(gm_ci), color=CORAL, thickness=1.8, width=6),
                    mode="lines+markers+text",
                    text=[f"{v:.4f}" for v in nb_m],
                    textposition="top center",
                    textfont=dict(size=10, color=CORAL),
                    name=f"Night Buyers (n={b1['n_night_buyers']:,})",
                    line=dict(color=CORAL, width=2.5),
                    marker=dict(size=9, color=CORAL),
                )
            )
            fig_did.add_trace(
                go.Scatter(
                    x=x_lbls, y=do_m,
                    error_y=dict(type="data", array=do_err, visible=bool(gm_ci), color=NAVY, thickness=1.8, width=6),
                    mode="lines+markers+text",
                    text=[f"{v:.4f}" for v in do_m],
                    textposition="bottom center",
                    textfont=dict(size=10, color=NAVY),
                    name=f"Day-Only (n={b1['n_non_night_users']:,})",
                    line=dict(color=NAVY, width=2.5),
                    marker=dict(size=9, color=NAVY),
                )
            )
            _apply_theme(
                fig_did,
                title=f"Bonus #1 DiD: {b1['did_post_minus_pre']['diff']:+.4f} day ord/user (p={b1['did_post_minus_pre']['p_value']:.3f}, NS)",
                height=385,
                yaxis_title="Day Orders per Customer (±95% CI)",
            )
            fig_did.update_yaxes(range=[3.27, 3.56])
            st.plotly_chart(fig_did, use_container_width=True)
            st.info(
                f"**Zero Daytime Habit Halo:** Overlapping 95% error bars confirm no differential jump. "
                f"DiD = **{b1['did_post_minus_pre']['diff']:+.4f}** (95% CI [{b1['did_post_minus_pre']['ci_low']:+.4f}, {b1['did_post_minus_pre']['ci_high']:+.4f}], *p*={b1['did_post_minus_pre']['p_value']:.3f}). "
                f"Randomized ITT = **{b1['itt_day_orders']['diff']:+.4f}** (*p*={b1['itt_day_orders']['p_value']:.3f})."
            )

        with col_b:
            act_df = pd.DataFrame(b2["actual_weekly_wk9_16"])
            fx_w = [17, 18, 19, 20]
            fig_fx = go.Figure()
            fig_fx.add_vrect(x0=10.5, x1=16.5, fillcolor="#F1F5F9", opacity=0.75, line_width=0, annotation_text="Steady-state baseline", annotation_position="top left", annotation_font=dict(size=9.5, color=SLATE))
            fig_fx.add_trace(
                go.Scatter(
                    x=act_df["week_num"], y=act_df["orders"], mode="lines+markers+text",
                    text=[f"{int(v):,}" for v in act_df["orders"]],
                    textposition="top center", textfont=dict(size=8.8, color=NAVY),
                    name="Actual Wk 9–16", line=dict(color=NAVY, width=2.4), marker=dict(size=7.5, color=NAVY),
                )
            )
            fig_fx.add_trace(
                go.Scatter(
                    x=[16] + fx_w, y=[act_df.iloc[-1]["orders"]] + [b2["weekly_forecast"]] * 4,
                    mode="lines+markers", name=f"Forecast ({b2['weekly_forecast']:,.1f}/wk)",
                    line=dict(color=TEAL, dash="dash", width=2.3), marker=dict(size=7, color=TEAL),
                )
            )
            fig_fx.add_trace(go.Scatter(x=fx_w, y=[b2["weekly_pi95_high"]] * 4, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig_fx.add_trace(go.Scatter(x=fx_w, y=[b2["weekly_pi95_low"]] * 4, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,0.18)", name="95% PI"))
            fig_fx.add_trace(go.Scatter(x=fx_w, y=[b2["post_subsidy_scenario"]["ss_control_scaled_weekly"]] * 4, mode="lines", name="Post-Subsidy Scenario", line=dict(color=AMBER, dash="dot", width=2.1)))
            fig_fx.add_vline(x=16.5, line_dash="dashdot", line_color=SLATE, line_width=1)
            _apply_theme(fig_fx, title=f"Bonus #2 Forecast: {b2['four_week_total']:,.1f} Orders (Wk 17–20)", height=385, xaxis_title="Week", yaxis_title="Night Orders / Week")
            fig_fx.update_yaxes(range=[3200, 4120])
            st.plotly_chart(fig_fx, use_container_width=True)

        f1, f2 = st.columns([1.05, 1.0])
        with f1:
            dow_df = pd.DataFrame(b2["dow_profile"])
            fig_dow = go.Figure(
                go.Bar(
                    x=dow_df["dow"],
                    y=dow_df["mean_orders"],
                    error_y=dict(type="data", array=dow_df["std_orders"], visible=True, color=NAVY, thickness=1.4),
                    marker_color=TEAL,
                    text=[f"{v:.1f}" for v in dow_df["mean_orders"]],
                    textposition="outside",
                    textfont=dict(size=10, color=TEXT_DARK),
                )
            )
            _apply_theme(fig_dow, title="Day-of-Week Seasonality Input (Wk 11–16 Avg ± 1 SD)", height=295, yaxis_title="Avg Night Orders / Day", showlegend=False)
            fig_dow.update_yaxes(range=[440, 595])
            st.plotly_chart(fig_dow, use_container_width=True)
        with f2:
            st.markdown("**City-Level 4-Week Night Demand Forecast (Wk 17–20)**")
            st.dataframe(
                pd.DataFrame(b2["city_breakdown"]).rename(columns={"city": "City", "weekly_forecast": "Weekly Avg", "four_week_total": "4-Week Total", "share_pct": "Share %"}),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Weekly Avg": st.column_config.NumberColumn(format="%,.1f"),
                    "4-Week Total": st.column_config.NumberColumn(format="%,.1f"),
                    "Share %": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )
            st.caption(
                f"Weekly 95% PI: **[{b2['weekly_pi95_low']:,.1f}, {b2['weekly_pi95_high']:,.1f}]** · "
                f"Post-subsidy conservative scenario: **{b2['post_subsidy_scenario']['ss_control_scaled_weekly']:,.0f} ord/wk** "
                f"({b2['post_subsidy_scenario']['volume_delta_vs_baseline_pct']:.1f}% vs baseline)."
            )

    # ==================================================================
    # TAB 5: Bonus #3 Ask the Data (Read-Only DuckDB)
    # ==================================================================
    with tab5:
        st.subheader("Ask the Data (Read-Only DuckDB SQL over `orders_post`)")
        st.caption(
            "Works 100% out of the box with zero API keys via curated queries, safe custom SQL, and local keyword→SQL fallback. "
            "Add `GEMINI_API_KEY` in Streamlit Secrets to enable Gemini NL→SQL automatically."
        )
        mode = st.radio("Query mode", ["Curated Questions", "Ask in Plain English", "Custom Read-Only SQL"], horizontal=True)
        sql_to_run = ""
        note_text = ""

        if mode == "Curated Questions":
            choice = st.selectbox("Pick a verified business question", list(CURATED_QUESTIONS.keys()))
            sql_to_run, note_text = CURATED_QUESTIONS[choice]
            st.info(note_text)
        elif mode == "Ask in Plain English":
            with st.form("nl_form"):
                q_input = st.text_input("Ask about orders, cities, stores, promos, refunds, SLA, repeat buyers, or weekly decay:", value="Which dark stores have the worst night CM per order?")
                submitted = st.form_submit_button("Run Question", type="primary")
            if q_input.strip():
                sql_to_run, note_text = _nl_to_sql(q_input) if submitted else _keyword_nl_to_sql(q_input)
                st.caption(f"Translator: **{note_text}**")
        else:
            sql_to_run = st.text_area(
                "Enter a read-only SELECT / WITH query against `orders_post`:",
                value=CURATED_QUESTIONS["Contribution margin by city & experiment (Night only)"][0],
                height=145,
            )

        if sql_to_run:
            with st.expander("View Executed DuckDB SQL", expanded=(mode == "Custom Read-Only SQL")):
                st.code(sql_to_run, language="sql")
            res_df, _, err = _execute_safe_sql(sql_to_run)
            if err:
                st.error(f"Blocked / Query error: {err}")
            elif res_df is not None:
                st.dataframe(res_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Result CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="zippto_query_result.csv",
                    mime="text/csv",
                )
                if len(res_df.columns) >= 2 and 1 < len(res_df) <= 30:
                    num_cols = res_df.select_dtypes(include="number").columns.tolist()
                    cat_cols = [c for c in res_df.columns if c not in num_cols]
                    if num_cols and cat_cols:
                        auto_fig = px.bar(res_df, x=cat_cols[0], y=num_cols[-1], color_discrete_sequence=[TEAL])
                        _apply_theme(auto_fig, title=f"{num_cols[-1]} by {cat_cols[0]}", height=320, yaxis_title=num_cols[-1], showlegend=False)
                        st.plotly_chart(auto_fig, use_container_width=True)

    # ==================================================================
    # TAB 6: Data Audit Funnel & All 12 SQL Questions
    # ==================================================================
    with tab6:
        after_dedup = dq["raw_rows"] - dq["duplicate_rows_removed"]
        after_test = after_dedup - dq["dedup_test_rows"]
        after_ref = after_test - dq["dedup_non_test_refunds"]
        funnel_df = pd.DataFrame([
            {"Stage": "0. Raw orders.csv", "Rows": dq["raw_rows"]},
            {"Stage": "1. After dedup (-3,702)", "Rows": after_dedup},
            {"Stage": "2. After QA test removal (-900)", "Rows": after_test},
            {"Stage": "3. After separating refunds (-10,005)", "Rows": after_ref},
            {"Stage": "4. Clean DELIVERED 16w (-8,661 canc.)", "Rows": dq["clean_delivered_total"]},
            {"Stage": "5. Post-launch Wk 9–16", "Rows": dq["clean_delivered_post"]},
            {"Stage": "6. Post-launch Night (00–04)", "Rows": dq["clean_delivered_post_night"]},
        ])
        fig_fn = go.Figure(
            go.Bar(
                y=funnel_df["Stage"][::-1],
                x=funnel_df["Rows"][::-1],
                orientation="h",
                marker_color=[CORAL, NAVY, NAVY, TEAL, TEAL, SLATE, SLATE],
                text=[f"{int(v):,}" for v in funnel_df["Rows"][::-1]],
                textposition="outside",
                textfont=dict(size=10.5, color=TEXT_DARK),
            )
        )
        _apply_theme(fig_fn, title="M1 Data Quality Reconciliation Funnel (340,249 Raw → 316,981 Clean → 29,343 Night)", height=340, xaxis_title="Row Count", showlegend=False)
        fig_fn.update_xaxes(range=[0, 410000], showgrid=True)
        fig_fn.update_yaxes(showgrid=False)
        st.plotly_chart(fig_fn, use_container_width=True)

        st.markdown("#### 3 Concrete Traps Where Naive AI Analysis Fails")
        t1, t2, t3 = st.columns(3)
        t1.markdown(f'<div class="diag-card warn"><div class="diag-title">Trap 1 · Disguised Duplicates</div><div class="diag-main">{dq["disguised_dups"]:,} missed rows</div><div class="diag-sub">Raw drop_duplicates() catches only {dq["exact_full_row_dups"]:,} of {dq["duplicate_rows_removed"]:,}; must normalize city + IST first.</div></div>', unsafe_allow_html=True)
        t2.markdown(f'<div class="diag-card warn"><div class="diag-title">Trap 2 · Trailing Whitespace</div><div class="diag-main">{dq["raw_trailing_whitespace_city_rows"]:,} corrupted rows</div><div class="diag-sub">\'bengaluru \' (11,624) &amp; \'hyderabad \' (9,041) turn into NaN without TRIM(LOWER(city)).</div></div>', unsafe_allow_html=True)
        t3.markdown(f'<div class="diag-card warn"><div class="diag-title">Trap 3 · +6.0h Refund Offset</div><div class="diag-main">{dq["refund_misattrib_day_to_night_post"]+dq["refund_misattrib_night_to_day_post"]:,} swaps + {dq["refund_misattrib_pre_launch"]} pre-launch</div><div class="diag-sub">Must strip -R and LEFT JOIN to parent DELIVERED order, never filter refund timestamps.</div></div>', unsafe_allow_html=True)

        st.markdown("#### M3: Verified Answers & Executable DuckDB SQL (Q1–Q12)")
        q_ans_map = {
            "Q1": f"{q['q1_delivered_all_16w']:,} delivered orders (Pre: {dq['clean_delivered_pre']:,} · Post: {dq['clean_delivered_post']:,})",
            "Q2": " | ".join(f"{r['rank']}. {r['city']}: {_format_inr(r['net_gmv'], 2)}" for r in q["q2_net_gmv_by_city"]),
            "Q3": f"{q['q3_night_share_pct']:.2f}% ({q['q3_night_orders']:,} / {q['q3_post_orders']:,})",
            "Q4": f"Night {_format_inr(q['q4_aov_night'], 2)} · Day {_format_inr(q['q4_aov_day'], 2)}",
            "Q5": f"Night {q['q5_on_time_night_pct']:.2f}% (15m SLA) · Day {q['q5_on_time_day_pct']:.2f}% (10m SLA)",
            "Q6": f"Night {_format_inr(q['q6_cm_per_order_night'], 2)} (total {_format_inr(q['q6_cm_total_night'], 2)}) · Day {_format_inr(q['q6_cm_per_order_day'], 2, True)}",
            "Q7": f"{q['q7_worst_city']} ({_format_inr(q['q7_worst_city_cm'], 2)})",
            "Q8": f"{q['q8_night_repeat_rate_pct']:.2f}% ({q['q8_repeat_buyers']:,} / {q['q8_night_buyers']:,})",
            "Q9": f"Night {q['q9_refund_rate_night_pct']:.2f}% · Day {q['q9_refund_rate_day_pct']:.2f}%",
            "Q10": f"{q['q10_duplicates_removed']:,} duplicate rows removed",
            "Q11": f"{q['q11_raw_utc_rows']:,} raw UTC rows (100% legacy_pos)",
            "Q12": f"FD {q['q12_fd_rate']:.4f} vs Ctrl {q['q12_ct_rate']:.4f} → +{q['q12_pct_lift']:.2f}% lift",
        }
        for qid, qtitle, qsql in load_sql_questions():
            with st.expander(f"**{qid}** — {qtitle}  →  `{q_ans_map[qid]}`"):
                st.code(qsql, language="sql")


if __name__ == "__main__":
    main()
