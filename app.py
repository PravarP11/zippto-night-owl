"""Zippto Night Owl — Interactive Executive Dashboard & Safe Ask-the-Data Copilot (Streamlit + DuckDB + Plotly)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PARQUET_PATH = ROOT / "data" / "cleaned_post.parquet"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
SQL_QUESTIONS_PATH = ROOT / "sql" / "02_12_questions.sql"

NAVY = "#1B2A4A"
TEAL = "#0F766E"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"

CITY_ORDER = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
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
      .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
      div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
      }
      div[data-testid="stMetricValue"] { font-size: 1.45rem; color: #1B2A4A; }
      .hero-bar {
        background: linear-gradient(90deg, #1B2A4A 0%, #0F766E 100%);
        color: white;
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
      }
      .hero-bar h1 { margin: 0; font-size: 1.55rem; color: white; }
      .hero-bar p { margin: 0.2rem 0 0 0; font-size: 0.88rem; color: #E2E8F0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(PARQUET_PATH)
    df["order_date_ist"] = pd.to_datetime(df["order_date_ist"])
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any]:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_readonly_duckdb() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    pq_posix = PARQUET_PATH.as_posix()
    con.execute(f"CREATE VIEW orders_post AS SELECT * FROM read_parquet('{pq_posix}')")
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
        con = get_readonly_duckdb()
        out_df = con.execute(safe_sql).df()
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
        "All 8 Gurugram and Hyderabad night stores dominate the bottom 10 due to low store-night density (~23 ord/night).",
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
        "Illustrates novelty decay from +36.57% in Week 9 down to -0.03% in Week 16.",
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
        "Compares promo-tagged orders (`NIGHT15`, `SAVE15`) vs organic (`NONE`) across Day and Night.",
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
        "Post-novelty steady-state DOW profile used to build the Bonus #2 four-week forecast.",
    ),
}


def _keyword_nl_to_sql(prompt: str) -> tuple[str, str]:
    p = prompt.lower()
    if any(k in p for k in ["store", "dark store", "worst store", "best store"]):
        if "best" in p or "top" in p:
            return (
                """SELECT store_id, city, COUNT(*) AS orders, ROUND(COUNT(*)/56.0, 1) AS ord_per_night, ROUND(AVG(full_cm), 2) AS cm_per_order, ROUND(SUM(full_cm), 2) AS total_cm
FROM orders_post WHERE is_night = TRUE GROUP BY 1, 2 ORDER BY cm_per_order DESC LIMIT 16""",
                "Keyword fallback → Top night dark stores by CM/order",
            )
        return CURATED_QUESTIONS["Worst 10 dark stores by night CM/order"][0], "Keyword fallback → Store-level night CM ranking"
    if any(k in p for k in ["week", "trend", "decay", "novelty"]):
        return CURATED_QUESTIONS["Weekly Free Delivery vs Control night orders"][0], "Keyword fallback → Weekly novelty decay"
    if any(k in p for k in ["hour", "midnight", "3 am", "2 am", "1 am"]):
        return CURATED_QUESTIONS["Hourly unit economics (all 24h post-launch)"][0], "Keyword fallback → Hourly unit economics"
    if any(k in p for k in ["promo", "discount", "night15", "save15"]):
        return CURATED_QUESTIONS["Top promo codes by refund rate & CM"][0], "Keyword fallback → Promo code breakdown"
    if any(k in p for k in ["refund", "on-time", "on time", "sla", "late"]):
        return (
            """SELECT city, CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart, COUNT(*) AS orders,
ROUND(100.0*AVG(CAST(is_on_time AS DOUBLE)), 2) AS on_time_pct,
ROUND(AVG(promised_minutes), 1) AS promised_min,
ROUND(AVG(delivered_minutes), 2) AS delivered_min,
ROUND(100.0*SUM(refund_amount)/SUM(gmv), 2) AS refund_rate_pct
FROM orders_post GROUP BY 1, 2 ORDER BY city, daypart DESC""",
            "Keyword fallback → SLA & refund rates by city/daypart",
        )
    if any(k in p for k in ["repeat", "loyalty", "buyer", "customer"]):
        return (
            """SELECT city, experiment_group, COUNT(*) AS night_buyers,
SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) AS repeat_buyers,
ROUND(100.0 * SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct,
ROUND(AVG(n_orders), 3) AS avg_night_orders
FROM (SELECT customer_id, city, experiment_group, COUNT(*) AS n_orders FROM orders_post WHERE is_night = TRUE GROUP BY 1, 2, 3)
GROUP BY 1, 2 ORDER BY city, experiment_group""",
            "Keyword fallback → Night repeat rate by city & experiment",
        )
    if any(k in p for k in ["dow", "day of week", "monday", "weekend", "forecast"]):
        return CURATED_QUESTIONS["Day-of-week night demand seasonality (Wk 11–16)"][0], "Keyword fallback → Steady-state DOW profile"
    if any(k in p for k in ["city", "bengaluru", "mumbai", "gurugram", "hyderabad", "gmv", "margin", "cm"]):
        return CURATED_QUESTIONS["Contribution margin by city & experiment (Night only)"][0], "Keyword fallback → City × Experiment night CM"
    return (
        """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart, COUNT(*) AS orders,
ROUND(SUM(net_gmv), 2) AS net_gmv, ROUND(AVG(gmv), 2) AS aov,
ROUND(AVG(full_cm), 2) AS cm_per_order, ROUND(100.0*AVG(CAST(is_on_time AS DOUBLE)), 2) AS on_time_pct,
ROUND(100.0*SUM(refund_amount)/SUM(gmv), 2) AS refund_rate_pct
FROM orders_post GROUP BY 1 ORDER BY 1 DESC""",
        "Keyword fallback → Post-launch Day vs Night overview",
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
                "night_enabled (bool), created_at_ist, order_date_ist, week_num (9-16), dow_num (0=Mon..6=Sun), "
                "day_of_week, order_hour (0..23), hour_band, is_night (bool), experiment_group (control/free_delivery), "
                "gmv, discount, delivery_fee, promo_code (NONE/SAVE15/NIGHT15), promised_minutes, delivered_minutes, "
                "is_on_time (bool), refund_amount, has_refund (bool), net_gmv, net_revenue, rider_cost, packaging_cost, "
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
                                    f"Return ONLY raw SQL with no markdown fences or explanation.\nSchema: {schema_desc}\nQuestion: {prompt}"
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


def _format_inr(v: float, decimals: int = 0) -> str:
    sign = "-" if v < 0 else ""
    return f"{sign}₹{abs(v):,.{decimals}f}"


def main() -> None:
    df = load_data()
    metrics = load_metrics()
    dq = metrics["dq"]
    ue = metrics["unit_economics"]
    exp = metrics["experiment"]
    b1 = metrics["bonus1_did"]
    b2 = metrics["bonus2_forecast"]

    st.markdown(
        """
        <div class="hero-bar">
          <h1>🦉 Zippto Night Owl — Executive Analytics Dashboard</h1>
          <p>Post-launch performance (28 Sep – 22 Nov 2026, Weeks 9–16) &nbsp;|&nbsp; 173,726 clean delivered orders &nbsp;|&nbsp; Dual-engine verified (DuckDB SQL + Python: 300/300 PASS)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar filters
    st.sidebar.header("Filters")
    sel_cities = st.sidebar.multiselect("City", CITY_ORDER, default=CITY_ORDER)
    sel_bands = st.sidebar.multiselect("Hour Band", BAND_ORDER, default=BAND_ORDER)
    wk_min, wk_max = st.sidebar.slider("Week (Post-Launch)", min_value=9, max_value=16, value=(9, 16))
    sel_exp = st.sidebar.multiselect(
        "Experiment Group",
        ["control", "free_delivery"],
        default=["control", "free_delivery"],
        format_func=lambda x: "Control (₹25 night fee)" if x == "control" else "Free Delivery (₹0 night fee)",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Verified Clean Dataset**\n"
        f"- Raw rows: {dq['raw_rows']:,}\n"
        f"- Dups removed: {dq['duplicate_rows_removed']:,}\n"
        f"- Clean delivered (16w): {dq['clean_delivered_total']:,}\n"
        f"- Post-launch: {dq['clean_delivered_post']:,} ({dq['clean_delivered_post_night']:,} night)"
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

    # KPI Row
    orders_n = int(len(fdf))
    net_gmv = float(fdf["net_gmv"].sum())
    aov = float(fdf["gmv"].mean())
    cm_per_order = float(fdf["full_cm"].mean())
    on_time_pct = float(fdf["is_on_time"].mean() * 100.0)
    cust_counts = fdf.groupby("customer_id")["order_id"].count()
    repeat_rate = float((cust_counts >= 2).mean() * 100.0) if len(cust_counts) else 0.0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Orders", f"{orders_n:,}")
    k2.metric("Net GMV", _format_inr(net_gmv, 0))
    k3.metric("AOV (GMV)", _format_inr(aov, 2))
    k4.metric("CM / Order", _format_inr(cm_per_order, 2))
    k5.metric("Repeat Rate (2+)", f"{repeat_rate:.2f}%")
    k6.metric("On-Time %", f"{on_time_pct:.2f}%")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview & Waterfall",
        "🏙️ City → Store Drill-Down",
        "🧪 Experiment & Novelty Decay",
        "🔮 DiD & 4-Week Forecast",
        "💬 Ask the Data",
    ])

    # TAB 1: Overview & Margin Waterfall
    with tab1:
        st.info(
            "**Executive Decision (CFO Memo):** End free delivery immediately; keep Bengaluru & Mumbai at the **₹25 fee**; "
            f"consolidate Gurugram & Hyderabad from 4 → 2 night dark stores (**+{_format_inr(ue['policy_impact']['net_8w_swing_vs_actual'], 0)}** projected 8-week night CM swing)."
        )
        c_left, c_right = st.columns([1.25, 1.0])
        with c_left:
            gm_m = float((fdf["net_revenue"] - fdf["delivery_fee"]).mean())
            fee_m = float(fdf["delivery_fee"].mean())
            rider_m = float(fdf["rider_cost"].mean())
            pkg_m = float(fdf["packaging_cost"].mean())
            store_m = float(fdf["night_store_cost"].mean())
            full_cm_m = float(fdf["full_cm"].mean())
            wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["relative", "relative", "relative", "relative", "relative", "total"],
                    x=["Goods Margin (22%)", "Delivery Fee", "Rider Cost", "Packaging", "Night Store Fixed", "Full CM / Order"],
                    y=[gm_m, fee_m, -rider_m, -pkg_m, -store_m, full_cm_m],
                    text=[f"+₹{gm_m:.2f}", f"+₹{fee_m:.2f}", f"-₹{rider_m:.2f}", f"-₹{pkg_m:.2f}", f"-₹{store_m:.2f}", _format_inr(full_cm_m, 2)],
                    textposition="outside",
                    increasing={"marker": {"color": TEAL}},
                    decreasing={"marker": {"color": CORAL}},
                    totals={"marker": {"color": NAVY if full_cm_m >= 0 else CORAL}},
                )
            )
            wf.update_layout(
                title="Filtered Margin Waterfall (₹ per Delivered Order)",
                height=390,
                yaxis_title="₹ / Order",
                margin=dict(t=45, b=25, l=45, r=20),
                plot_bgcolor="white",
            )
            st.plotly_chart(wf, use_container_width=True)

        with c_right:
            hb = (
                fdf.groupby("hour_band", as_index=False)
                .agg(orders=("order_id", "count"), cm_per_order=("full_cm", "mean"), total_cm=("full_cm", "sum"))
            )
            hb["hour_band"] = pd.Categorical(hb["hour_band"], categories=BAND_ORDER, ordered=True)
            hb = hb.sort_values("hour_band")
            fig_hb = px.bar(
                hb,
                x="hour_band",
                y="cm_per_order",
                color=hb["cm_per_order"].ge(0).map({True: "Profitable", False: "Loss"}),
                color_discrete_map={"Profitable": TEAL, "Loss": CORAL},
                text=hb["cm_per_order"].map(lambda v: f"₹{v:+.2f}"),
                title="Full CM / Order by Hour Band",
            )
            fig_hb.update_traces(textposition="outside")
            fig_hb.add_hline(y=0, line_color=NAVY, line_width=1)
            fig_hb.update_layout(height=390, showlegend=False, yaxis_title="₹ / Order", xaxis_title="", margin=dict(t=45, b=25, l=45, r=20), plot_bgcolor="white")
            st.plotly_chart(fig_hb, use_container_width=True)

        st.caption(
            f"Filtered refund-cash sensitivity: **{_format_inr(float(fdf['cm_after_cash_refund'].mean()), 2)}/order** "
            f"(refund rate = {float(fdf['refund_amount'].sum() / fdf['gmv'].sum() * 100):.2f}%, total refunded GMV = {_format_inr(float(fdf['refund_amount'].sum()), 0)})."
        )

    # TAB 2: City -> Store Drill-Down
    with tab2:
        drill_city = st.selectbox("Select City to Inspect Dark Stores (Night Orders)", [c for c in CITY_ORDER if c in sel_cities], index=0)
        night_fdf = fdf.loc[fdf["is_night"]]
        if night_fdf.empty:
            st.info("No Night (00:00–04:00) orders inside the current sidebar filter selection.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                city_exp = (
                    night_fdf.groupby(["city", "experiment_group"], as_index=False)
                    .agg(orders=("order_id", "count"), cm_per_order=("full_cm", "mean"), total_cm=("full_cm", "sum"))
                )
                fig_ce = px.bar(
                    city_exp,
                    x="city",
                    y="cm_per_order",
                    color="experiment_group",
                    barmode="group",
                    color_discrete_map={"control": TEAL, "free_delivery": CORAL},
                    text=city_exp["cm_per_order"].map(lambda v: f"₹{v:+.1f}"),
                    title="Night CM / Order by City & Experiment Group",
                )
                fig_ce.update_traces(textposition="outside")
                fig_ce.add_hline(y=0, line_color=NAVY)
                fig_ce.update_layout(height=360, xaxis_title="", yaxis_title="₹ / Order", margin=dict(t=45, b=20), plot_bgcolor="white")
                st.plotly_chart(fig_ce, use_container_width=True)

            with c2:
                n_days = max(1, int(night_fdf["order_date_ist"].nunique()))
                store_city_df = (
                    night_fdf.loc[night_fdf["city"] == drill_city]
                    .groupby("store_id", as_index=False)
                    .agg(
                        orders=("order_id", "count"),
                        var_cm=("variable_cm", "mean"),
                        full_cm=("full_cm", "mean"),
                        total_cm=("full_cm", "sum"),
                        on_time_pct=("is_on_time", lambda s: float(s.mean() * 100)),
                    )
                )
                store_city_df["orders_per_night"] = store_city_df["orders"] / n_days
                fig_st = px.bar(
                    store_city_df.sort_values("orders_per_night", ascending=False),
                    x="store_id",
                    y="orders_per_night",
                    color=store_city_df["orders_per_night"].ge(ue["breakeven"]["breakeven_orders_ctrl"]).map({True: "Above BE", False: "Below BE"}),
                    color_discrete_map={"Above BE": TEAL, "Below BE": CORAL},
                    text=store_city_df["orders_per_night"].map(lambda v: f"{v:.1f}"),
                    title=f"{drill_city}: Dark-Store Night Density vs {ue['breakeven']['breakeven_orders_ctrl']:.1f} Break-Even",
                )
                fig_st.add_hline(y=ue["breakeven"]["breakeven_orders_ctrl"], line_dash="dash", line_color=AMBER, annotation_text="₹25 Fee BE (37.1)")
                fig_st.update_traces(textposition="outside")
                fig_st.update_layout(height=360, xaxis_title="", yaxis_title="Orders / Store-Night", margin=dict(t=45, b=20), plot_bgcolor="white")
                st.plotly_chart(fig_st, use_container_width=True)

            st.subheader(f"{drill_city} — Night Dark-Store Drill-Down Table")
            show_st = store_city_df.sort_values("full_cm", ascending=False).copy()
            show_st["orders_per_night"] = show_st["orders_per_night"].round(1)
            show_st["var_cm"] = show_st["var_cm"].round(2)
            show_st["full_cm"] = show_st["full_cm"].round(2)
            show_st["total_cm"] = show_st["total_cm"].round(2)
            show_st["on_time_pct"] = show_st["on_time_pct"].round(2)
            st.dataframe(show_st, use_container_width=True, hide_index=True)

    # TAB 3: Experiment & Novelty Decay
    with tab3:
        st.caption(
            f"SRM Check: Control {exp['srm']['control_users']:,} ({exp['srm']['control_pct']:.2f}%) vs Free Delivery "
            f"{exp['srm']['free_delivery_users']:,} ({exp['srm']['free_delivery_pct']:.2f}%), χ²={exp['srm']['chi2']:.4f}, p={exp['srm']['p_value']:.3f} (PASS) &nbsp;|&nbsp; "
            f"City balance: χ²={exp['city_balance']['chi2']:.4f}, p={exp['city_balance']['p_value']:.3f} (PASS) &nbsp;|&nbsp; "
            f"Pre-orders p={exp['pre_balance']['pre_orders']['p_value']:.3f}, Pre-GMV p={exp['pre_balance']['pre_gmv']['p_value']:.3f}, Tenure {exp['pre_balance']['tenure_days']['diff']:.2f}d (p={exp['pre_balance']['tenure_days']['p_value']:.4f})."
        )
        wk_df = pd.DataFrame(exp["weekly_novelty_decay"])
        fig_nd = go.Figure()
        fig_nd.add_trace(
            go.Scatter(
                x=wk_df["week_num"], y=wk_df["lift_ci_high"],
                mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip",
            )
        )
        fig_nd.add_trace(
            go.Scatter(
                x=wk_df["week_num"], y=wk_df["lift_ci_low"],
                mode="lines", line={"width": 0}, fill="tonexty",
                fillcolor="rgba(220,38,38,0.14)", name="95% CI",
            )
        )
        fig_nd.add_trace(
            go.Scatter(
                x=wk_df["week_num"], y=wk_df["pct_lift"],
                mode="lines+markers+text",
                line={"color": NAVY, "width": 2.6},
                marker={"size": 9, "color": [CORAL if s else SLATE for s in wk_df["significant"]]},
                text=[f"{v:+.2f}%" for v in wk_df["pct_lift"]],
                textposition="top center",
                name="Observed Lift (%)",
            )
        )
        fig_nd.add_hline(y=0, line_dash="dash", line_color="#334155")
        fig_nd.update_layout(
            title="Weekly Novelty Decay: Free Delivery Lift Evaporated from +36.57% (Wk 9) to -0.03% (Wk 16)",
            xaxis_title="Week (9–16 = Experiment Weeks 1–8)",
            yaxis_title="Night Orders / Assigned User Lift (%)",
            height=380,
            plot_bgcolor="white",
            margin=dict(t=48, b=35),
        )
        st.plotly_chart(fig_nd, use_container_width=True)

        oc = exp["outcomes"]
        summary_rows = [
            {"Metric": "Night Conversion (≥1 order)", "Free Delivery": f"{oc['night_conversion']['rate_fd']:.2f}%", "Control": f"{oc['night_conversion']['rate_ctrl']:.2f}%", "Diff / Lift": f"{oc['night_conversion']['diff_pp']:+.2f} pp", "p-value": f"{oc['night_conversion']['p_value']:.3f}"},
            {"Metric": "Night Orders / Assigned User", "Free Delivery": f"{oc['night_orders_per_user']['mean_fd']:.4f}", "Control": f"{oc['night_orders_per_user']['mean_ctrl']:.4f}", "Diff / Lift": f"+{oc['night_orders_per_user']['pct_lift']:.2f}%", "p-value": f"{oc['night_orders_per_user']['p_value']:.2e}"},
            {"Metric": "Night Orders / Night Buyer", "Free Delivery": f"{oc['night_orders_per_buyer']['mean_fd']:.4f}", "Control": f"{oc['night_orders_per_buyer']['mean_ctrl']:.4f}", "Diff / Lift": f"+{oc['night_orders_per_buyer']['pct_lift']:.2f}%", "p-value": f"{oc['night_orders_per_buyer']['p_value']:.2e}"},
            {"Metric": "Night Repeat (2+ / buyer)", "Free Delivery": f"{oc['night_repeat_per_buyer']['rate_fd']:.2f}%", "Control": f"{oc['night_repeat_per_buyer']['rate_ctrl']:.2f}%", "Diff / Lift": f"{oc['night_repeat_per_buyer']['diff_pp']:+.2f} pp", "p-value": f"{oc['night_repeat_per_buyer']['p_value']:.2e}"},
            {"Metric": "Night AOV (GMV)", "Free Delivery": _format_inr(oc['night_aov']['mean_fd'], 2), "Control": _format_inr(oc['night_aov']['mean_ctrl'], 2), "Diff / Lift": _format_inr(oc['night_aov']['diff'], 2), "p-value": f"{oc['night_aov']['p_value']:.3f}"},
            {"Metric": "Night Variable CM / User", "Free Delivery": _format_inr(oc['night_var_cm_per_user']['mean_fd'], 2), "Control": _format_inr(oc['night_var_cm_per_user']['mean_ctrl'], 2), "Diff / Lift": f"{oc['night_var_cm_per_user']['pct_lift']:+.2f}%", "p-value": f"{oc['night_var_cm_per_user']['p_value']:.2e}"},
            {"Metric": "Night Full CM / User", "Free Delivery": _format_inr(oc['night_full_cm_per_user']['mean_fd'], 2), "Control": _format_inr(oc['night_full_cm_per_user']['mean_ctrl'], 2), "Diff / Lift": _format_inr(oc['night_full_cm_per_user']['diff'], 2), "p-value": f"{oc['night_full_cm_per_user']['p_value']:.2e}"},
            {"Metric": "Day Orders / User (ITT)", "Free Delivery": f"{oc['day_orders_per_user_itt']['mean_fd']:.4f}", "Control": f"{oc['day_orders_per_user_itt']['mean_ctrl']:.4f}", "Diff / Lift": f"{oc['day_orders_per_user_itt']['pct_lift']:+.2f}%", "p-value": f"{oc['day_orders_per_user_itt']['p_value']:.3f}"},
            {"Metric": "Total CM (Day+Night) / User", "Free Delivery": _format_inr(oc['total_cm_per_user']['mean_fd'], 2), "Control": _format_inr(oc['total_cm_per_user']['mean_ctrl'], 2), "Diff / Lift": f"{_format_inr(oc['total_cm_per_user']['diff'], 2)} ({oc['total_cm_per_user']['pct_lift']:+.2f}%)", "p-value": f"{oc['total_cm_per_user']['p_value']:.2e}"},
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # TAB 4: Bonus #1 DiD & Bonus #2 Forecast
    with tab4:
        col_a, col_b = st.columns(2)
        with col_a:
            fig_did = go.Figure()
            fig_did.add_trace(go.Scatter(x=["Pre (Wk 1–8)", "Post (Wk 9–16)"], y=[b1["did_pre_day_orders"]["mean_fd"], b1["did_post_day_orders"]["mean_fd"]], mode="lines+markers+text", text=[f"{b1['did_pre_day_orders']['mean_fd']:.4f}", f"{b1['did_post_day_orders']['mean_fd']:.4f}"], textposition="top center", name=f"Night Buyers (n={b1['n_night_buyers']:,})", line={"color": CORAL, "width": 2.6}, marker={"size": 9}))
            fig_did.add_trace(go.Scatter(x=["Pre (Wk 1–8)", "Post (Wk 9–16)"], y=[b1["did_pre_day_orders"]["mean_ctrl"], b1["did_post_day_orders"]["mean_ctrl"]], mode="lines+markers+text", text=[f"{b1['did_pre_day_orders']['mean_ctrl']:.4f}", f"{b1['did_post_day_orders']['mean_ctrl']:.4f}"], textposition="bottom center", name=f"Day-Only (n={b1['n_non_night_users']:,})", line={"color": NAVY, "width": 2.6}, marker={"size": 9}))
            fig_did.update_layout(title=f"Bonus #1 DiD: {b1['did_post_minus_pre']['diff']:+.4f} (p={b1['did_post_minus_pre']['p_value']:.3f}, NS)", yaxis_title="Day Orders / User", yaxis_range=[3.32, 3.49], height=370, plot_bgcolor="white")
            st.plotly_chart(fig_did, use_container_width=True)
            st.caption(f"95% CI [{b1['did_post_minus_pre']['ci_low']:+.4f}, {b1['did_post_minus_pre']['ci_high']:+.4f}]. Both ITT (p={b1['itt_day_orders']['p_value']:.3f}) and DiD reject a daytime habit halo.")

        with col_b:
            act_df = pd.DataFrame(b2["actual_weekly_wk9_16"])
            fx_w = [17, 18, 19, 20]
            fig_fx = go.Figure()
            fig_fx.add_trace(go.Scatter(x=act_df["week_num"], y=act_df["orders"], mode="lines+markers", name="Actual Wk 9–16", line={"color": NAVY, "width": 2.4}))
            fig_fx.add_trace(go.Scatter(x=[16] + fx_w, y=[act_df.iloc[-1]["orders"]] + [b2["weekly_forecast"]] * 4, mode="lines+markers", name=f"Forecast ({b2['weekly_forecast']:,.1f}/wk)", line={"color": TEAL, "dash": "dash", "width": 2.2}))
            fig_fx.add_trace(go.Scatter(x=fx_w, y=[b2["weekly_pi95_high"]] * 4, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
            fig_fx.add_trace(go.Scatter(x=fx_w, y=[b2["weekly_pi95_low"]] * 4, mode="lines", line={"width": 0}, fill="tonexty", fillcolor="rgba(15,118,110,0.18)", name="95% PI"))
            fig_fx.add_trace(go.Scatter(x=fx_w, y=[b2["post_subsidy_scenario"]["ss_control_scaled_weekly"]] * 4, mode="lines", name="Post-Subsidy Scenario", line={"color": AMBER, "dash": "dot", "width": 2.0}))
            fig_fx.update_layout(title=f"Bonus #2 Forecast: {b2['four_week_total']:,.1f} Night Orders (Wk 17–20)", xaxis_title="Week", yaxis_title="Night Orders / Week", height=370, plot_bgcolor="white")
            st.plotly_chart(fig_fx, use_container_width=True)
            st.dataframe(pd.DataFrame(b2["city_breakdown"]), use_container_width=True, hide_index=True)

    # TAB 5: Bonus #3 Ask the Data (Read-Only DuckDB + Curated + Optional Gemini NL-to-SQL)
    with tab5:
        st.subheader("Ask the Data (Read-Only DuckDB SQL over `orders_post`)")
        st.caption(
            "Works 100% out of the box with zero API keys via curated queries, safe custom SQL, and local keyword→SQL fallback. "
            "If `GEMINI_API_KEY` is configured in Streamlit Secrets, natural-language questions automatically upgrade to Gemini NL→SQL."
        )
        mode = st.radio("Query mode", ["Curated Questions", "Ask in Plain English", "Custom Read-Only SQL"], horizontal=True)
        sql_to_run = ""
        note_text = ""

        if mode == "Curated Questions":
            choice = st.selectbox("Pick a verified business question", list(CURATED_QUESTIONS.keys()))
            sql_to_run, note_text = CURATED_QUESTIONS[choice]
            st.info(note_text)
        elif mode == "Ask in Plain English":
            q_input = st.text_input("Ask about orders, cities, stores, promos, refunds, SLA, or weekly decay:", value="Which dark stores have the worst night CM per order?")
            if q_input.strip():
                sql_to_run, note_text = _keyword_nl_to_sql(q_input) if not st.button("Run Question", type="primary") else _nl_to_sql(q_input)
                st.caption(f"Translator: **{note_text}**")
        else:
            sql_to_run = st.text_area(
                "Enter a read-only SELECT / WITH query against `orders_post`:",
                value=CURATED_QUESTIONS["Contribution margin by city & experiment (Night only)"][0],
                height=140,
            )

        if sql_to_run:
            with st.expander("View Executed DuckDB SQL", expanded=(mode == "Custom Read-Only SQL")):
                st.code(sql_to_run, language="sql")
            res_df, final_sql, err = _execute_safe_sql(sql_to_run)
            if err:
                st.error(f"Blocked / Query error: {err}")
            elif res_df is not None:
                st.dataframe(res_df, use_container_width=True, hide_index=True)
                st.caption(f"Returned {len(res_df):,} row(s) safely from in-memory DuckDB view `orders_post` (read-only).")
                if len(res_df.columns) >= 2 and len(res_df) <= 30:
                    num_cols = res_df.select_dtypes(include="number").columns.tolist()
                    cat_cols = [c for c in res_df.columns if c not in num_cols]
                    if num_cols and cat_cols:
                        auto_fig = px.bar(res_df, x=cat_cols[0], y=num_cols[-1], color_discrete_sequence=[TEAL], title=f"{num_cols[-1]} by {cat_cols[0]}")
                        auto_fig.update_layout(height=300, plot_bgcolor="white", margin=dict(t=40, b=20))
                        st.plotly_chart(auto_fig, use_container_width=True)


if __name__ == "__main__":
    main()
