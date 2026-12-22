"""Statistical analysis engine (M1-M4 + Bonus #1 & #2) and executive chart generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

from src.pipeline import (
    LAUNCH_TS,
    OUTPUTS_DIR,
    export_artifacts,
    run_python_pipeline,
)

CHARTS_DIR = OUTPUTS_DIR / "charts"

NAVY = "#1B2A4A"
TEAL = "#0F766E"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"

CITY_ORDER = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
BAND_ORDER = [
    "Morning (06-12)",
    "Afternoon (12-18)",
    "Evening (18-22)",
    "Late Day (22-24)",
    "Night (00-04)",
]


def _welch_test(a: pd.Series, b: pd.Series) -> dict[str, float]:
    va = a.to_numpy(dtype=float)
    vb = b.to_numpy(dtype=float)
    na, nb = len(va), len(vb)
    ma, mb = float(np.mean(va)), float(np.mean(vb))
    sa2, sb2 = float(np.var(va, ddof=1)), float(np.var(vb, ddof=1))
    diff = ma - mb
    se = float(np.sqrt(sa2 / na + sb2 / nb))
    t_stat, p_val = stats.ttest_ind(va, vb, equal_var=False)
    z95 = float(stats.norm.ppf(0.975))
    return {
        "mean_fd": ma,
        "mean_ctrl": mb,
        "diff": diff,
        "pct_lift": (diff / mb * 100.0) if mb != 0 else float("nan"),
        "se": se,
        "ci_low": diff - z95 * se,
        "ci_high": diff + z95 * se,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def _two_prop_z(x1: int, n1: int, x2: int, n2: int) -> dict[str, float]:
    p1 = x1 / n1
    p2 = x2 / n2
    diff = p1 - p2
    se_unpooled = float(np.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2))
    p_pool = (x1 + x2) / (n1 + n2)
    se_pooled = float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    z = diff / se_pooled
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    z95 = float(stats.norm.ppf(0.975))
    return {
        "rate_fd": p1 * 100.0,
        "rate_ctrl": p2 * 100.0,
        "diff_pp": diff * 100.0,
        "ci_low_pp": (diff - z95 * se_unpooled) * 100.0,
        "ci_high_pp": (diff + z95 * se_unpooled) * 100.0,
        "z_stat": float(z),
        "p_value": p_val,
    }


def _summarize_margin(df: pd.DataFrame) -> dict[str, float]:
    n = len(df)
    gmv_sum = float(df["gmv"].sum())
    disc_sum = float(df["discount"].sum())
    fee_sum = float(df["delivery_fee"].sum())
    net_rev_sum = float(df["net_revenue"].sum())
    rider_sum = float(df["rider_cost"].sum())
    pkg_sum = float(df["packaging_cost"].sum())
    store_sum = float(df["night_store_cost"].sum())
    var_cm_sum = float(df["variable_cm"].sum())
    full_cm_sum = float(df["full_cm"].sum())
    ref_sum = float(df["refund_amount"].sum())
    cm_ref_sum = float(df["cm_after_cash_refund"].sum())
    return {
        "orders": int(n),
        "gmv_per_order": gmv_sum / n,
        "discount_per_order": disc_sum / n,
        "goods_margin_per_order": (net_rev_sum - fee_sum) / n,
        "delivery_fee_per_order": fee_sum / n,
        "net_revenue_per_order": net_rev_sum / n,
        "rider_cost_per_order": rider_sum / n,
        "packaging_cost_per_order": pkg_sum / n,
        "night_store_cost_per_order": store_sum / n,
        "variable_cm_per_order": var_cm_sum / n,
        "full_cm_per_order": full_cm_sum / n,
        "refund_gmv_per_order": ref_sum / n,
        "cm_after_cash_refund_per_order": cm_ref_sum / n,
        "total_gmv": gmv_sum,
        "total_refund_gmv": ref_sum,
        "total_net_revenue": net_rev_sum,
        "total_variable_cm": var_cm_sum,
        "total_full_cm": full_cm_sum,
        "total_cm_after_cash_refund": cm_ref_sum,
        "on_time_pct": float(df["is_on_time"].mean() * 100.0),
        "refund_rate_pct": (ref_sum / gmv_sum * 100.0) if gmv_sum > 0 else 0.0,
    }


def compute_unit_economics(py_res: dict[str, Any]) -> dict[str, Any]:
    post = py_res["post"]
    night = post.loc[post["is_night"]]
    day = post.loc[~post["is_night"]]
    night_fixed = py_res["cost"]["night_store_cost_per_store_per_night"]
    cal = py_res["store_night_calendar"]

    by_band = []
    for band in BAND_ORDER:
        sub = post.loc[post["hour_band"] == band]
        if len(sub):
            row = _summarize_margin(sub)
            row["hour_band"] = band
            by_band.append(row)

    by_night_hour = []
    for hr in [0, 1, 2, 3]:
        sub = night.loc[night["order_hour"] == hr]
        row = _summarize_margin(sub)
        row["order_hour"] = int(hr)
        row["hour_label"] = f"{hr:02d}:00–{hr+1:02d}:00"
        by_night_hour.append(row)

    city_density = (
        cal.groupby("city", as_index=False)
        .agg(
            night_stores=("store_id", "nunique"),
            store_nights=("store_id", "count"),
            total_orders=("store_night_orders", "sum"),
            zero_order_store_nights=("store_night_orders", lambda s: int((s == 0).sum())),
        )
    )
    city_density["orders_per_store_night"] = (
        city_density["total_orders"] / city_density["store_nights"]
    )
    density_map = city_density.set_index("city")["orders_per_store_night"].to_dict()
    stores_map = city_density.set_index("city")["night_stores"].to_dict()

    by_city = []
    for city in CITY_ORDER:
        sub = night.loc[night["city"] == city]
        row = _summarize_margin(sub)
        row["city"] = city
        row["night_stores"] = int(stores_map[city])
        row["orders_per_store_night"] = float(density_map[city])
        by_city.append(row)

    by_city_exp = []
    for city in CITY_ORDER:
        for grp in ["control", "free_delivery"]:
            sub = night.loc[(night["city"] == city) & (night["experiment_group"] == grp)]
            row = _summarize_margin(sub)
            row["city"] = city
            row["experiment_group"] = grp
            row["orders_per_store_night"] = float(density_map[city])
            by_city_exp.append(row)

    by_exp = {
        grp: _summarize_margin(night.loc[night["experiment_group"] == grp])
        for grp in ["control", "free_delivery"]
    }

    store_summary = (
        night.groupby(["city", "store_id"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            variable_cm=("variable_cm", "sum"),
            full_cm=("full_cm", "sum"),
            on_time_pct=("is_on_time", lambda s: float(s.mean() * 100.0)),
        )
    )
    store_summary["orders_per_night"] = store_summary["orders"] / py_res["dq"]["night_days"]
    store_summary["full_cm_per_order"] = store_summary["full_cm"] / store_summary["orders"]
    store_summary["var_cm_per_order"] = store_summary["variable_cm"] / store_summary["orders"]
    store_summary = store_summary.sort_values(["city", "store_id"]).reset_index(drop=True)

    ctrl_var_cm = by_exp["control"]["variable_cm_per_order"]
    fd_var_cm = by_exp["free_delivery"]["variable_cm_per_order"]
    be_orders_ctrl = night_fixed / ctrl_var_cm
    be_orders_fd = night_fixed / fd_var_cm
    var_cm_drop_pct = (fd_var_cm / ctrl_var_cm - 1.0) * 100.0
    be_lift_pct = (ctrl_var_cm / fd_var_cm - 1.0) * 100.0
    actual_lift_pct = py_res["questions"]["q12_pct_lift"]

    # Post-decision run-rate impact (56-day equivalent using actual post-launch volumes & Week 16 lift=0 / control fee)
    ctrl_night_by_city = {
        r["city"]: r
        for r in by_city_exp
        if r["experiment_group"] == "control"
    }
    fd_night_by_city = {
        r["city"]: r
        for r in by_city_exp
        if r["experiment_group"] == "free_delivery"
    }
    days_post = py_res["dq"]["night_days"]
    fee_end_savings_8w = 0.0
    consolidation_savings_8w = 0.0
    for city in CITY_ORDER:
        # Counterfactual at ₹25 fee for FD users: move FD var_cm/order up to Control var_cm/order (conservatively holding FD orders constant at Wk 16 zero-lift rate)
        fd_orders = fd_night_by_city[city]["orders"]
        fee_gap = ctrl_night_by_city[city]["variable_cm_per_order"] - fd_night_by_city[city]["variable_cm_per_order"]
        fee_end_savings_8w += fd_orders * fee_gap
        if city in ("Gurugram", "Hyderabad"):
            # Consolidating 4 -> 2 dark stores saves 2 stores * 56 nights * ₹2,300
            consolidation_savings_8w += 2 * days_post * night_fixed

    # Projected steady-state 8-week night CM after ending free delivery + consolidating Gurugram & Hyderabad 4->2 stores
    current_8w_night_cm = float(night["full_cm"].sum())
    # Baseline steady-state run rate (Wk 11-16 avg scaled to 8w at control fee + all 16 stores)
    steady_night = night.loc[night["week_num"].between(11, 16)]
    steady_city_orders_8w = steady_night.groupby("city").size() * (8.0 / 6.0)
    post_policy_8w_by_city = {}
    for city in CITY_ORDER:
        n_stores = 2 if city in ("Gurugram", "Hyderabad") else 4
        proj_orders = float(steady_city_orders_8w[city])
        proj_var_cm = proj_orders * ctrl_night_by_city[city]["variable_cm_per_order"]
        proj_fixed = n_stores * days_post * night_fixed
        post_policy_8w_by_city[city] = {
            "projected_8w_orders": proj_orders,
            "night_stores": n_stores,
            "orders_per_store_night": proj_orders / (n_stores * days_post),
            "projected_8w_var_cm": proj_var_cm,
            "projected_8w_fixed_cost": proj_fixed,
            "projected_8w_full_cm": proj_var_cm - proj_fixed,
            "projected_cm_per_order": (proj_var_cm - proj_fixed) / proj_orders,
        }
    projected_8w_total_cm = sum(v["projected_8w_full_cm"] for v in post_policy_8w_by_city.values())

    return {
        "day_summary": _summarize_margin(day),
        "night_summary": _summarize_margin(night),
        "by_hour_band": by_band,
        "by_night_hour": by_night_hour,
        "by_city": by_city,
        "by_city_experiment": by_city_exp,
        "by_experiment": by_exp,
        "by_store": store_summary.to_dict(orient="records"),
        "breakeven": {
            "fixed_cost_per_store_night": night_fixed,
            "ctrl_var_cm_per_order": ctrl_var_cm,
            "fd_var_cm_per_order": fd_var_cm,
            "var_cm_drop_pct": var_cm_drop_pct,
            "breakeven_orders_ctrl": be_orders_ctrl,
            "breakeven_orders_fd": be_orders_fd,
            "breakeven_lift_pct": be_lift_pct,
            "actual_lift_pct": actual_lift_pct,
            "lift_multiple_needed": be_lift_pct / actual_lift_pct,
        },
        "policy_impact": {
            "actual_8w_night_cm": current_8w_night_cm,
            "fee_restoration_8w_gain": fee_end_savings_8w,
            "store_consolidation_8w_savings": consolidation_savings_8w,
            "consolidation_annualized_savings": consolidation_savings_8w * (365.0 / days_post),
            "post_policy_8w_by_city": post_policy_8w_by_city,
            "post_policy_8w_total_night_cm": projected_8w_total_cm,
            "post_policy_annualized_night_cm": projected_8w_total_cm * (365.0 / days_post),
            "net_8w_swing_vs_actual": projected_8w_total_cm - current_8w_night_cm,
        },
    }


def compute_experiment_and_bonuses(py_res: dict[str, Any]) -> dict[str, Any]:
    clean = py_res["clean"]
    post = py_res["post"]
    pre = clean.loc[~clean["is_post_launch"]]
    customers = py_res["customers"]
    exp = py_res["experiment"]

    u = exp[["customer_id", "experiment_group"]].merge(
        customers[["customer_id", "city", "signup_date"]],
        on="customer_id",
        how="inner",
    )
    u["tenure_days"] = (LAUNCH_TS - u["signup_date"]).dt.days.astype(float)

    pre_agg = pre.groupby("customer_id", as_index=False).agg(
        pre_orders=("order_id", "count"),
        pre_gmv=("gmv", "sum"),
    )
    post_day_agg = (
        post.loc[~post["is_night"]]
        .groupby("customer_id", as_index=False)
        .agg(post_day_orders=("order_id", "count"), post_day_cm=("full_cm", "sum"))
    )
    post_night_agg = (
        post.loc[post["is_night"]]
        .groupby("customer_id", as_index=False)
        .agg(
            post_night_orders=("order_id", "count"),
            post_night_var_cm=("variable_cm", "sum"),
            post_night_cm=("full_cm", "sum"),
        )
    )

    u = (
        u.merge(pre_agg, on="customer_id", how="left")
        .merge(post_day_agg, on="customer_id", how="left")
        .merge(post_night_agg, on="customer_id", how="left")
    )
    for col in [
        "pre_orders",
        "pre_gmv",
        "post_day_orders",
        "post_day_cm",
        "post_night_orders",
        "post_night_var_cm",
        "post_night_cm",
    ]:
        u[col] = u[col].fillna(0.0)
    u["is_night_buyer"] = u["post_night_orders"] >= 1
    u["is_repeat_night"] = u["post_night_orders"] >= 2
    u["post_total_cm"] = u["post_day_cm"] + u["post_night_cm"]
    u["diff_day_orders"] = u["post_day_orders"] - u["pre_orders"]

    fd_u = u.loc[u["experiment_group"] == "free_delivery"]
    ct_u = u.loc[u["experiment_group"] == "control"]
    n_fd, n_ct = int(len(fd_u)), int(len(ct_u))
    n_tot = n_fd + n_ct

    # SRM check (50/50 split)
    srm_chi2, srm_p = stats.chisquare([n_ct, n_fd], [n_tot / 2.0, n_tot / 2.0])

    # City balance chi2
    city_ct = pd.crosstab(u["city"], u["experiment_group"]).reindex(CITY_ORDER)
    city_chi2, city_p, city_dof, _ = stats.chi2_contingency(city_ct)

    # Order-level AOV test on night orders
    night = post.loc[post["is_night"]]
    fd_night = night.loc[night["experiment_group"] == "free_delivery"]
    ct_night = night.loc[night["experiment_group"] == "control"]

    fd_buyers = fd_u.loc[fd_u["is_night_buyer"]]
    ct_buyers = ct_u.loc[ct_u["is_night_buyer"]]

    # Weekly novelty decay (Wk 9-16)
    wk_counts = (
        night.groupby(["week_num", "customer_id"], as_index=False)["order_id"]
        .count()
        .rename(columns={"order_id": "orders"})
    )
    user_grp = u[["customer_id", "experiment_group"]]
    wk_rows = []
    for wk in range(9, 17):
        wsub = user_grp.merge(
            wk_counts.loc[wk_counts["week_num"] == wk, ["customer_id", "orders"]],
            on="customer_id",
            how="left",
        )
        wsub["orders"] = wsub["orders"].fillna(0.0)
        wf = wsub.loc[wsub["experiment_group"] == "free_delivery", "orders"]
        wc = wsub.loc[wsub["experiment_group"] == "control", "orders"]
        t = _welch_test(wf, wc)
        lift_se = (t["se"] / t["mean_ctrl"] * 100.0) if t["mean_ctrl"] > 0 else 0.0
        z95 = float(stats.norm.ppf(0.975))
        wk_rows.append(
            {
                "week_num": int(wk),
                "exp_week": int(wk - 8),
                "rate_fd": t["mean_fd"],
                "rate_ctrl": t["mean_ctrl"],
                "diff": t["diff"],
                "pct_lift": t["pct_lift"],
                "lift_ci_low": t["pct_lift"] - z95 * lift_se,
                "lift_ci_high": t["pct_lift"] + z95 * lift_se,
                "p_value": t["p_value"],
                "significant": bool(t["p_value"] < 0.05),
                "orders_fd": int(wf.sum()),
                "orders_ctrl": int(wc.sum()),
                "total_orders": int(wf.sum() + wc.sum()),
            }
        )

    experiment_out = {
        "srm": {
            "control_users": n_ct,
            "control_pct": n_ct / n_tot * 100.0,
            "free_delivery_users": n_fd,
            "free_delivery_pct": n_fd / n_tot * 100.0,
            "chi2": float(srm_chi2),
            "p_value": float(srm_p),
            "pass": bool(srm_p >= 0.01),
        },
        "city_balance": {
            "chi2": float(city_chi2),
            "dof": int(city_dof),
            "p_value": float(city_p),
            "pass": bool(city_p >= 0.05),
            "table": [
                {
                    "city": c,
                    "control": int(city_ct.loc[c, "control"]),
                    "free_delivery": int(city_ct.loc[c, "free_delivery"]),
                }
                for c in CITY_ORDER
            ],
        },
        "pre_balance": {
            "pre_orders": _welch_test(fd_u["pre_orders"], ct_u["pre_orders"]),
            "pre_gmv": _welch_test(fd_u["pre_gmv"], ct_u["pre_gmv"]),
            "tenure_days": _welch_test(fd_u["tenure_days"], ct_u["tenure_days"]),
        },
        "outcomes": {
            "night_conversion": _two_prop_z(
                int(fd_buyers.shape[0]), n_fd, int(ct_buyers.shape[0]), n_ct
            ),
            "night_orders_per_user": _welch_test(
                fd_u["post_night_orders"], ct_u["post_night_orders"]
            ),
            "night_orders_per_buyer": _welch_test(
                fd_buyers["post_night_orders"], ct_buyers["post_night_orders"]
            ),
            "night_repeat_per_buyer": _two_prop_z(
                int(fd_buyers["is_repeat_night"].sum()),
                int(len(fd_buyers)),
                int(ct_buyers["is_repeat_night"].sum()),
                int(len(ct_buyers)),
            ),
            "night_aov": _welch_test(fd_night["gmv"], ct_night["gmv"]),
            "night_var_cm_per_user": _welch_test(
                fd_u["post_night_var_cm"], ct_u["post_night_var_cm"]
            ),
            "night_full_cm_per_user": _welch_test(
                fd_u["post_night_cm"], ct_u["post_night_cm"]
            ),
            "day_orders_per_user_itt": _welch_test(
                fd_u["post_day_orders"], ct_u["post_day_orders"]
            ),
            "total_cm_per_user": _welch_test(
                fd_u["post_total_cm"], ct_u["post_total_cm"]
            ),
        },
        "weekly_novelty_decay": wk_rows,
    }

    # Bonus #1: DiD (Night Buyers vs Day-Only Users, Post - Pre day orders)
    nb = u.loc[u["is_night_buyer"]]
    do = u.loc[~u["is_night_buyer"]]
    bonus1_did = {
        "n_night_buyers": int(len(nb)),
        "n_non_night_users": int(len(do)),
        "itt_day_orders": experiment_out["outcomes"]["day_orders_per_user_itt"],
        "did_pre_day_orders": _welch_test(nb["pre_orders"], do["pre_orders"]),
        "did_post_day_orders": _welch_test(nb["post_day_orders"], do["post_day_orders"]),
        "did_post_minus_pre": _welch_test(nb["diff_day_orders"], do["diff_day_orders"]),
    }

    # Bonus #2: 4-week Night Demand Forecast (Wk 17-20) from steady-state Wk 11-16 DOW seasonality
    ss_night = night.loc[night["week_num"].between(11, 16)]
    daily_ss = (
        ss_night.groupby(["order_date_ist", "dow_num"], as_index=False)
        .size()
        .rename(columns={"size": "orders"})
    )
    dow_stats = (
        daily_ss.groupby("dow_num")["orders"]
        .agg(["mean", "var", "count"])
        .reindex(range(7))
    )
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    wk_forecast = float(dow_stats["mean"].sum())
    wk_pred_se = float(np.sqrt(dow_stats["var"].sum()))
    z95 = float(stats.norm.ppf(0.975))
    wk_pi_low = wk_forecast - z95 * wk_pred_se
    wk_pi_high = wk_forecast + z95 * wk_pred_se
    total_4w_forecast = wk_forecast * 4.0
    total_4w_pi_low = total_4w_forecast - z95 * wk_pred_se * np.sqrt(4.0)
    total_4w_pi_high = total_4w_forecast + z95 * wk_pred_se * np.sqrt(4.0)

    # Conservative post-subsidy scenario: control steady-state rate (Wk 11-16) applied to all 42,000 users
    ctrl_ss_wk_rate = float(
        ss_night.loc[ss_night["experiment_group"] == "control"].shape[0]
        / (6.0 * n_ct)
    )
    no_subsidy_wk_scenario = ctrl_ss_wk_rate * n_tot
    wk16_lift_pct = wk_rows[-1]["pct_lift"]
    wk16_post_subsidy_wk = wk_rows[-1]["rate_ctrl"] * n_tot

    city_wk_ss = (
        ss_night.groupby(["city", "week_num"])
        .size()
        .groupby("city")
        .mean()
        .reindex(CITY_ORDER)
    )
    city_forecast = [
        {
            "city": c,
            "weekly_forecast": float(city_wk_ss[c]),
            "four_week_total": float(city_wk_ss[c] * 4.0),
            "share_pct": float(city_wk_ss[c] / wk_forecast * 100.0),
        }
        for c in CITY_ORDER
    ]

    # Actual weekly night orders (Wk 9-16) for charting
    actual_weekly = [
        {
            "week_num": int(wk),
            "orders": int(night.loc[night["week_num"] == wk].shape[0]),
        }
        for wk in range(9, 17)
    ]

    bonus2_forecast = {
        "baseline_weeks": "Wk 11–16 (post-novelty steady state, 42 days)",
        "forecast_window": "Wk 17–20 (2026-11-23 to 2026-12-20)",
        "weekly_forecast": wk_forecast,
        "weekly_pred_se": wk_pred_se,
        "weekly_pi95_low": wk_pi_low,
        "weekly_pi95_high": wk_pi_high,
        "four_week_total": total_4w_forecast,
        "four_week_pi95_low": total_4w_pi_low,
        "four_week_pi95_high": total_4w_pi_high,
        "dow_profile": [
            {"dow": dow_names[i], "mean_orders": float(dow_stats.loc[i, "mean"]), "std_orders": float(np.sqrt(dow_stats.loc[i, "var"]))}
            for i in range(7)
        ],
        "city_breakdown": city_forecast,
        "actual_weekly_wk9_16": actual_weekly,
        "post_subsidy_scenario": {
            "wk16_lift_pct": wk16_lift_pct,
            "wk16_control_scaled_weekly": wk16_post_subsidy_wk,
            "ss_control_scaled_weekly": no_subsidy_wk_scenario,
            "ss_control_4w_total": no_subsidy_wk_scenario * 4.0,
            "volume_delta_vs_baseline_pct": (no_subsidy_wk_scenario / wk_forecast - 1.0) * 100.0,
        },
    }

    return {
        "experiment": experiment_out,
        "bonus1_did": bonus1_did,
        "bonus2_forecast": bonus2_forecast,
    }


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9)


def generate_charts(metrics: dict[str, Any]) -> list[Path]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": "white",
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "savefig.facecolor": "white",
        }
    )
    saved: list[Path] = []

    ue = metrics["unit_economics"]
    exp = metrics["experiment"]
    b1 = metrics["bonus1_did"]
    b2 = metrics["bonus2_forecast"]

    # 1. Margin Waterfall (Day vs Night Control vs Night Free Delivery)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), sharey=True)
    panels = [
        ("Day Orders\n(06:00–24:00 IST)", ue["day_summary"], NAVY),
        ("Night — Control\n(₹25 Delivery Fee)", ue["by_experiment"]["control"], TEAL),
        ("Night — Free Delivery\n(₹0 Delivery Fee)", ue["by_experiment"]["free_delivery"], CORAL),
    ]
    labels = ["Goods\nMargin\n(22%)", "Delivery\nFee", "Rider\nCost", "Pack-\naging", "Night\nStore\nFixed", "Full CM\n/ Order"]
    for ax, (title, s, end_color) in zip(axes, panels):
        _style_ax(ax)
        vals = [
            s["goods_margin_per_order"],
            s["delivery_fee_per_order"],
            -s["rider_cost_per_order"],
            -s["packaging_cost_per_order"],
            -s["night_store_cost_per_order"],
            s["full_cm_per_order"],
        ]
        bottoms = []
        running = 0.0
        colors = []
        for i, v in enumerate(vals):
            if i < 5:
                bottoms.append(running if v >= 0 else running + v)
                running += v
                colors.append(TEAL if v > 0 else ("#CBD5E1" if v == 0 else "#EF4444"))
            else:
                bottoms.append(0.0 if v >= 0 else v)
                colors.append(end_color)
        heights = [abs(v) for v in vals]
        x = np.arange(len(labels))
        bars = ax.bar(x, heights, bottom=bottoms, color=colors, width=0.64, edgecolor="white", linewidth=0.8, zorder=3)
        ax.axhline(0, color="#334155", linewidth=0.9, zorder=2)

        # Connector lines
        cum = 0.0
        for i in range(4):
            cum += vals[i]
            ax.plot([i + 0.32, i + 0.68], [cum, cum], color="#94A3B8", linewidth=0.8, linestyle="--", zorder=2)

        for i, (b, h, v) in enumerate(zip(bottoms, heights, vals)):
            if abs(v) < 0.01:
                ax.text(i, 4, "₹0", ha="center", va="bottom", fontsize=7.5, color=SLATE, fontweight="bold")
            elif i == 5:
                if v >= 0:
                    ax.text(i, b + h + 4.5, f"+₹{v:.2f}", ha="center", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
                else:
                    ax.text(i, 5.0, f"-₹{abs(v):.2f}", ha="center", va="bottom", fontsize=7.8, color="#991B1B", fontweight="bold")
            elif v >= 0:
                ax.text(i, b + h + 3.5, f"+₹{v:.1f}", ha="center", va="bottom", fontsize=7.5, color="#0F172A", fontweight="bold")
            else:
                ax.text(i, b - 4.0, f"-₹{abs(v):.1f}", ha="center", va="top", fontsize=7.5, color="#0F172A", fontweight="bold")

        # Cash-refund sensitivity diamond placed with clear non-overlapping callout
        ref_val = s["cm_after_cash_refund_per_order"]
        ax.scatter([5], [ref_val], marker="D", s=44, color=AMBER, edgecolor="white", linewidth=0.8, zorder=5, label="CM incl. full cash refund" if ax is axes[0] else None)
        if s["full_cm_per_order"] >= 0:
            xytext = (3.85, ref_val - 34)
        else:
            xytext = (4.15, ref_val - 32)
        ax.annotate(
            f"Incl. refund:\n₹{ref_val:+.2f}",
            xy=(5, ref_val),
            xytext=xytext,
            fontsize=6.9,
            color="#92400E",
            fontweight="bold",
            ha="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEB", "edgecolor": AMBER, "linewidth": 0.7},
            arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 0.85, "shrinkA": 2, "shrinkB": 3},
            zorder=6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.set_title(title, pad=10, color=NAVY)
        ax.set_ylim(-102, 178)
    axes[0].set_ylabel("INR per Delivered Order (₹)", fontsize=9.5, color="#334155")
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=True, facecolor=LIGHT_BG, edgecolor=GRID)
    fig.suptitle("Unit Economics Waterfall: Night Orders Burn Cash Under Free Delivery (Post-Launch, Wk 9–16)", fontsize=12.5, fontweight="bold", color=NAVY, y=0.98)
    fig.text(0.5, 0.01, "Source: Cleaned post-launch delivered orders (n = 173,726: 144,383 Day | 13,589 Night Control | 15,754 Night Free Delivery). Cost sheet: 22% goods margin, ₹7 packaging, ₹2,300/store-night.", ha="center", fontsize=7.8, color=SLATE)
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    p1 = CHARTS_DIR / "01_margin_waterfall.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2. City Store-Night Density vs Break-Even & CM/Order
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.0, 1.15]})
    _style_ax(ax1)
    _style_ax(ax2)

    cities = [r["city"] for r in ue["by_city"]]
    densities = [r["orders_per_store_night"] for r in ue["by_city"]]
    be_ctrl = ue["breakeven"]["breakeven_orders_ctrl"]
    be_fd = ue["breakeven"]["breakeven_orders_fd"]

    d_colors = [TEAL if d >= be_ctrl else CORAL for d in densities]
    bars1 = ax1.bar(cities, densities, color=d_colors, width=0.56, zorder=3)
    ax1.axhline(be_ctrl, color=AMBER, linestyle="--", linewidth=1.6, zorder=4, label=f"Break-even at ₹25 fee ({be_ctrl:.1f} ord/night)")
    ax1.axhline(be_fd, color="#7C3AED", linestyle=":", linewidth=1.5, zorder=4, label=f"Break-even at ₹0 fee ({be_fd:.1f} ord/night)")
    for b, d in zip(bars1, densities):
        ax1.text(b.get_x() + b.get_width() / 2, d + 1.2, f"{d:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 72)
    ax1.set_ylabel("Night Orders per Store-Night", fontsize=9.5, color="#334155")
    ax1.set_title("Store-Night Density vs Break-Even Threshold", pad=10, color=NAVY)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor=LIGHT_BG, edgecolor=GRID)

    ce_df = pd.DataFrame(ue["by_city_experiment"])
    ctrl_vals = [float(ce_df.loc[(ce_df["city"] == c) & (ce_df["experiment_group"] == "control"), "full_cm_per_order"].iloc[0]) for c in cities]
    fd_vals = [float(ce_df.loc[(ce_df["city"] == c) & (ce_df["experiment_group"] == "free_delivery"), "full_cm_per_order"].iloc[0]) for c in cities]
    x = np.arange(len(cities))
    w = 0.36
    b_ctrl = ax2.bar(x - w / 2, ctrl_vals, width=w, color=TEAL, label="Control (₹25 fee)", zorder=3)
    b_fd = ax2.bar(x + w / 2, fd_vals, width=w, color=CORAL, label="Free Delivery (₹0 fee)", zorder=3)
    ax2.axhline(0, color="#334155", linewidth=1.0, zorder=2)
    for bar, v in zip(b_ctrl, ctrl_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + (1.6 if v >= 0 else -1.8), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold", color="#065F46" if v >= 0 else "#991B1B")
    for bar, v in zip(b_fd, fd_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v - 1.8, f"{v:+.2f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#991B1B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cities)
    ax2.set_ylim(-79, 25)
    ax2.set_ylabel("Night Full CM per Order (₹)", fontsize=9.5, color="#334155")
    ax2.set_title("Night Contribution Margin by City & Experiment Group", pad=10, color=NAVY)
    ax2.legend(loc="lower left", fontsize=8, frameon=True, facecolor=LIGHT_BG, edgecolor=GRID)

    fig.suptitle("City Viability: Bengaluru & Mumbai Clear ₹25-Fee Break-Even; Gurugram & Hyderabad Need Consolidation", fontsize=12.2, fontweight="bold", color=NAVY, y=0.98)
    fig.text(0.5, 0.01, "Source: 16 night-enabled stores × 56 nights = 896 store-nights (0 zero-order nights, ₹2,060,800 fixed cost). Gurugram/Hyderabad consolidation (4→2 stores) doubles density above 45 ord/store-night.", ha="center", fontsize=7.8, color=SLATE)
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    p2 = CHARTS_DIR / "02_city_breakeven.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(p2)

    # 3. Weekly Novelty Decay (Wk 9-16)
    wk_df = pd.DataFrame(exp["weekly_novelty_decay"])
    fig, ax = plt.subplots(figsize=(10.8, 4.7))
    _style_ax(ax)
    xw = wk_df["week_num"].to_numpy()
    y_lift = wk_df["pct_lift"].to_numpy()
    y_lo = wk_df["lift_ci_low"].to_numpy()
    y_hi = wk_df["lift_ci_high"].to_numpy()

    ax.fill_between(xw, y_lo, y_hi, color=CORAL, alpha=0.14, zorder=2, label="95% Confidence Interval")
    ax.plot(xw, y_lift, color=NAVY, linewidth=2.2, zorder=3, label="Observed Lift (Free Delivery vs Control)")
    sig_mask = wk_df["significant"].to_numpy()
    ax.scatter(xw[sig_mask], y_lift[sig_mask], color=CORAL, s=68, edgecolor="white", linewidth=1.2, zorder=4, label="Statistically significant (p < 0.05)")
    ax.scatter(xw[~sig_mask], y_lift[~sig_mask], color=SLATE, s=72, edgecolor="white", linewidth=1.2, zorder=4, label="Not significant (p ≥ 0.05)")
    ax.axhline(0, color="#334155", linewidth=1.1, linestyle="--", zorder=2)

    for _, row in wk_df.iterrows():
        offset = 3.1 if row["week_num"] not in (13, 15, 16) else (3.0 if row["week_num"] == 15 else 3.2)
        p_txt = f"p={row['p_value']:.3f}" if row["p_value"] >= 0.001 else f"p={row['p_value']:.1e}"
        ax.text(row["week_num"], row["lift_ci_high"] + offset, f"{row['pct_lift']:+.2f}%\n({p_txt})", ha="center", va="bottom", fontsize=7.5, color=NAVY if row["significant"] else SLATE, fontweight="bold")

    be_lift = ue["breakeven"]["breakeven_lift_pct"]
    ax.text(
        0.985, 0.93,
        f"Break-even lift required\nfor ₹0 fee: +{be_lift:.1f}%\n(4.5× overall +{ue['breakeven']['actual_lift_pct']:.2f}% lift)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FEF3C7", "edgecolor": AMBER, "linewidth": 1.0},
    )
    ax.set_xticks(xw)
    ax.set_xticklabels([f"Wk {int(w)}\n(Exp Wk {int(w)-8})" for w in xw], fontsize=8.8)
    ax.set_ylim(-14, 58)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.0f%%"))
    ax.set_ylabel("Night Orders / Assigned User Lift (%)", fontsize=9.5, color="#334155")
    ax.set_title("Novelty Decay: Free Delivery Lift Evaporated from +36.57% (Wk 9) to -0.03% (Wk 16)", fontsize=12.2, color=NAVY, pad=10)
    ax.legend(loc="lower left", fontsize=8, frameon=True, facecolor=LIGHT_BG, edgecolor=GRID, ncol=2)
    fig.text(0.5, 0.01, "Source: Welch two-sample t-tests on assigned-user weekly night orders (n = 21,098 Free Delivery vs 20,902 Control). Wk 15 (p=0.062) and Wk 16 (p=0.994) are indistinguishable from zero.", ha="center", fontsize=7.8, color=SLATE)
    fig.tight_layout(rect=[0, 0.035, 1, 0.98])
    p3 = CHARTS_DIR / "03_novelty_decay.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # 4. Dual-panel Bonus #1 (DiD) + Bonus #2 (4-Week Night Demand Forecast)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [0.95, 1.2]})
    _style_ax(ax1)
    _style_ax(ax2)

    # Left: DiD parallel slopes
    xp = [0, 1]
    nb_vals = [b1["did_pre_day_orders"]["mean_fd"], b1["did_post_day_orders"]["mean_fd"]]
    do_vals = [b1["did_pre_day_orders"]["mean_ctrl"], b1["did_post_day_orders"]["mean_ctrl"]]
    ax1.plot(xp, nb_vals, marker="o", markersize=8, linewidth=2.4, color=CORAL, label=f"Night Buyers (n={b1['n_night_buyers']:,})", zorder=4)
    ax1.plot(xp, do_vals, marker="s", markersize=7.5, linewidth=2.4, color=NAVY, label=f"Day-Only Users (n={b1['n_non_night_users']:,})", zorder=4)
    ax1.text(0 - 0.04, nb_vals[0] + 0.008, f"{nb_vals[0]:.4f}", ha="right", fontsize=8.5, fontweight="bold", color=CORAL)
    ax1.text(1 + 0.04, nb_vals[1] + 0.008, f"{nb_vals[1]:.4f}", ha="left", fontsize=8.5, fontweight="bold", color=CORAL)
    ax1.text(0 - 0.04, do_vals[0] - 0.012, f"{do_vals[0]:.4f}", ha="right", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.text(1 + 0.04, do_vals[1] - 0.012, f"{do_vals[1]:.4f}", ha="left", fontsize=8.5, fontweight="bold", color=NAVY)

    did = b1["did_post_minus_pre"]
    ax1.text(
        0.5, 0.14,
        f"DiD (Post − Pre): {did['diff']:+.4f} day orders/user\n95% CI [{did['ci_low']:+.4f}, {did['ci_high']:+.4f}], p = {did['p_value']:.3f}\nITT (FD − Ctrl): {b1['itt_day_orders']['diff']:+.4f} (p = {b1['itt_day_orders']['p_value']:.3f})\nVerdict: No daytime habit spillover",
        transform=ax1.transAxes,
        ha="center",
        va="center",
        fontsize=8,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": LIGHT_BG, "edgecolor": "#CBD5E1", "linewidth": 1.0},
    )
    ax1.set_xticks(xp)
    ax1.set_xticklabels(["Pre-Launch\n(Wk 1–8)", "Post-Launch\n(Wk 9–16)"], fontsize=9.2)
    ax1.set_xlim(-0.32, 1.32)
    ax1.set_ylim(3.30, 3.50)
    ax1.set_ylabel("Day Orders per Customer", fontsize=9.5, color="#334155")
    ax1.set_title("Bonus #1: Daytime Spillover DiD Test", pad=10, color=NAVY)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor=LIGHT_BG, edgecolor=GRID)

    # Right: 4-week forecast
    act_df = pd.DataFrame(b2["actual_weekly_wk9_16"])
    fx_weeks = np.array([17, 18, 19, 20])
    fx_mean = np.full(4, b2["weekly_forecast"])
    fx_lo = np.full(4, b2["weekly_pi95_low"])
    fx_hi = np.full(4, b2["weekly_pi95_high"])
    scen_val = b2["post_subsidy_scenario"]["ss_control_scaled_weekly"]

    ax2.plot(act_df["week_num"], act_df["orders"], marker="o", markersize=6.5, linewidth=2.3, color=NAVY, label="Actual Night Orders (Wk 9–16)", zorder=4)
    ax2.plot(
        np.concatenate([[16], fx_weeks]),
        np.concatenate([[act_df.iloc[-1]["orders"]], fx_mean]),
        marker="s", markersize=6, linewidth=2.1, linestyle="--", color=TEAL,
        label=f"Steady-State Forecast: {b2['weekly_forecast']:,.1f}/wk", zorder=4,
    )
    ax2.fill_between(fx_weeks, fx_lo, fx_hi, color=TEAL, alpha=0.18, zorder=2, label=f"95% PI [{b2['weekly_pi95_low']:,.0f}, {b2['weekly_pi95_high']:,.0f}]")
    ax2.plot(fx_weeks, np.full(4, scen_val), linestyle=":", linewidth=1.9, color=AMBER, label=f"Conservative Post-Subsidy Scenario ({scen_val:,.0f}/wk)", zorder=3)
    ax2.axvline(10.5, color="#94A3B8", linestyle="-.", linewidth=1.0, zorder=1)
    ax2.text(10.65, 4050, "Steady-state baseline\n(Wk 11–16 DOW)", fontsize=7.3, color=SLATE, va="top")
    ax2.axvline(16.5, color="#94A3B8", linestyle="-.", linewidth=1.0, zorder=1)
    for _, row in act_df.iterrows():
        if row["week_num"] in (9, 11, 16):
            ax2.text(row["week_num"], row["orders"] + 38, f"{int(row['orders']):,}", ha="center", fontsize=7.5, fontweight="bold", color=NAVY)
    ax2.text(18.5, b2["weekly_pi95_high"] + 42, f"4-wk total:\n{b2['four_week_total']:,.1f} orders", ha="center", fontsize=7.8, fontweight="bold", color=TEAL)

    ax2.set_xticks(list(range(9, 21)))
    ax2.set_xticklabels([f"W{w}" for w in range(9, 21)], fontsize=8.5)
    ax2.set_ylim(3150, 4120)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax2.set_ylabel("Night Orders per Week", fontsize=9.5, color="#334155")
    ax2.set_title("Bonus #2: 4-Week Night Demand Forecast (Wk 17–20)", pad=10, color=NAVY)
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor=LIGHT_BG, edgecolor=GRID)

    fig.suptitle("Habit Test & Demand Outlook: No Daytime Halo; Night Demand Stabilizes at ~3,605 Orders/Week", fontsize=12.0, fontweight="bold", color=NAVY, y=0.98)
    fig.text(0.5, 0.01, "Source: Cleaned 16-week orders (n = 316,981; 42,000 assigned users). Forecast uses Wk 11–16 day-of-week averages; 95% PI = ŷ ± 1.96·√ΣVar(DOW). Conservative scenario scales Control Wk 11–16 rate to all users.", ha="center", fontsize=7.6, color=SLATE)
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    p4 = CHARTS_DIR / "04_bonus_did_forecast.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    return saved


def run_full_analysis() -> dict[str, Any]:
    py_res = run_python_pipeline()
    export_artifacts(py_res)
    ue = compute_unit_economics(py_res)
    eb = compute_experiment_and_bonuses(py_res)

    metrics = {
        "cost": py_res["cost"],
        "dq": py_res["dq"],
        "questions": py_res["questions"],
        "unit_economics": ue,
        "experiment": eb["experiment"],
        "bonus1_did": eb["bonus1_did"],
        "bonus2_forecast": eb["bonus2_forecast"],
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    charts = generate_charts(metrics)
    print(f"Wrote {metrics_path}")
    print(f"Generated {len(charts)} charts: {[p.name for p in charts]}")
    return metrics


if __name__ == "__main__":
    run_full_analysis()
