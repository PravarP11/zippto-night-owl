"""Vectorized Pandas/NumPy ETL pipeline and DuckDB SQL runner for Zippto Night Owl."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
OUTPUTS_DIR = ROOT_DIR / "outputs"

LAUNCH_TS = pd.Timestamp("2026-09-28 00:00:00")
WEEK1_START = pd.Timestamp("2026-08-03")
NIGHT_HOURS = (0, 1, 2, 3)

CITY_MAP: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def load_cost_sheet(data_dir: Path = DATA_DIR) -> dict[str, float]:
    with (data_dir / "cost_sheet.json").open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {
        "gross_margin_on_goods": float(raw["gross_margin_on_goods"]),
        "packaging_cost_per_order": float(raw["packaging_cost_per_order"]),
        "night_store_cost_per_store_per_night": float(
            raw["night_store_cost_per_store_per_night_inr"]
        ),
    }


def _assign_hour_band(hours: pd.Series) -> pd.Series:
    conds = [
        hours.isin(NIGHT_HOURS),
        hours.between(6, 11),
        hours.between(12, 17),
        hours.between(18, 21),
        hours.isin((22, 23)),
    ]
    labels = [
        "Night (00-04)",
        "Morning (06-12)",
        "Afternoon (12-18)",
        "Evening (18-22)",
        "Late Day (22-24)",
    ]
    return pd.Series(
        np.select(conds, labels, default="Early (04-06)"),
        index=hours.index,
        dtype="object",
    )


def run_python_pipeline(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Independent vectorized Pandas/NumPy ETL pipeline (does not invoke DuckDB)."""
    cost = load_cost_sheet(data_dir)
    gm_rate = cost["gross_margin_on_goods"]
    pkg_cost = cost["packaging_cost_per_order"]
    night_fixed = cost["night_store_cost_per_store_per_night"]

    raw_str = pd.read_csv(
        data_dir / "orders.csv", dtype=str, keep_default_na=False
    )
    customers = pd.read_csv(data_dir / "customers.csv")
    stores = pd.read_csv(data_dir / "stores.csv")
    riders = pd.read_csv(data_dir / "riders.csv")
    experiment = pd.read_csv(data_dir / "experiment_assignment.csv")
    rider_costs = pd.read_csv(data_dir / "cost_rider_by_hour.csv").rename(
        columns={"hour": "order_hour"}
    )

    customers["city"] = customers["city"].astype(str).str.strip()
    customers["signup_date"] = pd.to_datetime(customers["signup_date"])
    stores["city"] = stores["city"].astype(str).str.strip()
    stores["night_enabled"] = stores["night_enabled"].astype(bool)
    riders["city"] = riders["city"].astype(str).str.strip()
    experiment["experiment_group"] = experiment["experiment_group"].astype(str).str.strip()
    experiment["assigned_at"] = pd.to_datetime(experiment["assigned_at"])
    rider_costs["order_hour"] = rider_costs["order_hour"].astype(int)
    rider_costs["rider_cost_per_order"] = rider_costs["rider_cost_per_order"].astype(float)

    raw_rows = int(len(raw_str))
    exact_full_row_dups = int(raw_str.duplicated(keep="first").sum())

    city_clean_key = raw_str["city"].str.strip().str.lower()
    city_norm = city_clean_key.map(CITY_MAP)
    unmapped_city_rows = int(city_norm.isna().sum())
    has_trailing_ws = raw_str["city"].ne(raw_str["city"].str.strip())
    is_non_canonical_city = raw_str["city"].ne(city_norm.fillna(""))
    trailing_ws_breakdown = {
        repr(k): int(v)
        for k, v in raw_str.loc[has_trailing_ws, "city"].value_counts().items()
    }
    raw_city_variant_breakdown = {
        repr(k): int(v)
        for k, v in raw_str.loc[is_non_canonical_city, "city"].value_counts().items()
    }

    is_utc_raw = raw_str["created_at"].str.endswith("Z")
    ts_str = (
        raw_str["created_at"]
        .str.replace("T", " ", regex=False)
        .str.rstrip("Z")
    )
    ts_parsed = pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M:%S")
    created_at_ist = ts_parsed.where(
        ~is_utc_raw, ts_parsed + pd.Timedelta(hours=5, minutes=30)
    )

    utc_legacy_share = float(
        (raw_str.loc[is_utc_raw, "source_system"] == "legacy_pos").mean() * 100.0
    )

    norm = pd.DataFrame(
        {
            "order_id": raw_str["order_id"],
            "customer_id": raw_str["customer_id"],
            "store_id": raw_str["store_id"],
            "rider_id": raw_str["rider_id"],
            "city_raw": raw_str["city"],
            "city": city_norm,
            "is_non_canonical_city": is_non_canonical_city,
            "has_trailing_whitespace": has_trailing_ws,
            "created_at_raw": raw_str["created_at"],
            "is_utc_raw": is_utc_raw,
            "created_at_ist": created_at_ist,
            "source_system": raw_str["source_system"],
            "status": raw_str["status"],
            "gmv": raw_str["gmv"].astype(float),
            "discount": raw_str["discount"].astype(float),
            "delivery_fee": raw_str["delivery_fee"].astype(float),
            "promo_code": raw_str["promo_code"].str.strip().replace("", "NONE"),
            "promised_minutes": raw_str["promised_minutes"].astype(int),
            "delivered_minutes": pd.to_numeric(
                raw_str["delivered_minutes"], errors="coerce"
            ),
            "is_test": raw_str["is_test"].eq("True"),
            "_src_rank": np.where(raw_str["source_system"].eq("app"), 0, 1),
            "_city_rank": is_non_canonical_city.astype(int),
        }
    )

    store_check = norm[["store_id", "city"]].merge(
        stores[["store_id", "city"]].rename(columns={"city": "store_city"}),
        on="store_id",
        how="left",
    )
    store_city_mismatches = int(
        (store_check["city"] != store_check["store_city"]).sum()
    )

    norm_compare_cols = [
        "order_id",
        "customer_id",
        "store_id",
        "rider_id",
        "city",
        "created_at_ist",
        "status",
        "gmv",
        "discount",
        "delivery_fee",
        "promo_code",
        "promised_minutes",
        "delivered_minutes",
        "is_test",
    ]
    norm_exact_dups = int(norm.duplicated(subset=norm_compare_cols, keep="first").sum())

    dup_all_mask = norm.duplicated(subset=["order_id"], keep=False)
    dup_df = norm.loc[dup_all_mask]
    diff_city = dup_df.groupby("order_id")["city_raw"].nunique().gt(1)
    diff_src = dup_df.groupby("order_id")["source_system"].nunique().gt(1)
    disguised_breakdown = {
        "diff_raw_city_only": int((diff_city & ~diff_src).sum()),
        "diff_source_system_only": int((~diff_city & diff_src).sum()),
        "diff_both_city_and_source": int((diff_city & diff_src).sum()),
        "identical_raw_order_ids": int((~diff_city & ~diff_src).sum()),
    }

    dedup = (
        norm.sort_values(["order_id", "_src_rank", "_city_rank", "created_at_raw"])
        .drop_duplicates(subset=["order_id"], keep="first")
        .drop(columns=["_src_rank", "_city_rank"])
        .reset_index(drop=True)
    )
    duplicate_rows_removed = int(raw_rows - len(dedup))

    test_dedup = dedup.loc[dedup["is_test"]]
    raw_test_rows = int(norm["is_test"].sum())
    dedup_test_rows = int(len(test_dedup))
    dedup_test_delivered = int((test_dedup["status"] == "DELIVERED").sum())
    dedup_test_cancelled = int((test_dedup["status"] == "CANCELLED").sum())
    dedup_test_refunded = int((test_dedup["status"] == "REFUNDED").sum())

    raw_non_test_cancelled = int(
        ((~norm["is_test"]) & (norm["status"] == "CANCELLED")).sum()
    )
    raw_cancelled_all = int((norm["status"] == "CANCELLED").sum())
    dedup_non_test_cancelled = int(
        ((~dedup["is_test"]) & (dedup["status"] == "CANCELLED")).sum()
    )
    raw_non_test_refunds = int(
        ((~norm["is_test"]) & (norm["status"] == "REFUNDED")).sum()
    )

    refunds = dedup.loc[(~dedup["is_test"]) & (dedup["status"] == "REFUNDED")].copy()
    refunds["parent_order_id"] = refunds["order_id"].str.replace(r"-R$", "", regex=True)
    refunds["refund_gmv"] = refunds["gmv"].abs()
    refunds = refunds.rename(columns={"created_at_ist": "refund_created_at_ist"})
    dedup_non_test_refunds = int(len(refunds))

    refunds_agg = (
        refunds.groupby("parent_order_id", as_index=False)
        .agg(
            refund_count=("order_id", "count"),
            refund_amount=("refund_gmv", "sum"),
            refund_created_at_ist=("refund_created_at_ist", "min"),
        )
    )

    clean = dedup.loc[(~dedup["is_test"]) & (dedup["status"] == "DELIVERED")].copy()
    clean = clean.drop(
        columns=["city_raw", "is_non_canonical_city", "has_trailing_whitespace", "created_at_raw", "is_utc_raw", "status", "is_test"]
    )

    refund_audit_df = refunds[["parent_order_id", "refund_created_at_ist"]].merge(
        clean[["order_id", "created_at_ist"]].rename(
            columns={"order_id": "parent_order_id", "created_at_ist": "parent_created_at_ist"}
        ),
        on="parent_order_id",
        how="left",
    )
    refund_unmatched = int(refund_audit_df["parent_created_at_ist"].isna().sum())
    refund_offset_hours = (
        refund_audit_df["refund_created_at_ist"] - refund_audit_df["parent_created_at_ist"]
    ).dt.total_seconds() / 3600.0
    p_is_post = refund_audit_df["parent_created_at_ist"] >= LAUNCH_TS
    r_is_post = refund_audit_df["refund_created_at_ist"] >= LAUNCH_TS
    p_is_night = refund_audit_df["parent_created_at_ist"].dt.hour.isin(NIGHT_HOURS)
    r_is_night = refund_audit_df["refund_created_at_ist"].dt.hour.isin(NIGHT_HOURS)
    refund_misattrib_pre = int((~p_is_post & r_is_post).sum())
    refund_misattrib_day_to_night_all = int((~p_is_night & r_is_night).sum())
    refund_misattrib_day_to_night_post = int((p_is_post & ~p_is_night & r_is_night).sum())
    refund_misattrib_night_to_day_post = int((p_is_post & p_is_night & ~r_is_night).sum())
    refund_misattrib_night_to_day = int((p_is_night & ~r_is_night).sum())

    clean["order_date_ist"] = clean["created_at_ist"].dt.normalize()
    clean["week_num"] = (
        ((clean["order_date_ist"] - WEEK1_START).dt.days // 7) + 1
    ).astype(int)
    clean["dow_num"] = clean["created_at_ist"].dt.dayofweek.astype(int)  # Mon=0..Sun=6
    clean["day_of_week"] = clean["created_at_ist"].dt.day_name()
    clean["order_hour"] = clean["created_at_ist"].dt.hour.astype(int)
    clean["hour_band"] = _assign_hour_band(clean["order_hour"])
    clean["is_post_launch"] = clean["created_at_ist"] >= LAUNCH_TS
    clean["is_night"] = clean["order_hour"].isin(NIGHT_HOURS)
    clean["is_on_time"] = clean["delivered_minutes"] <= clean["promised_minutes"]

    clean = clean.merge(
        stores[["store_id", "night_enabled"]], on="store_id", how="inner"
    )
    clean = clean.merge(
        customers[["customer_id", "signup_date"]], on="customer_id", how="inner"
    )
    clean = clean.merge(
        experiment[["customer_id", "experiment_group"]], on="customer_id", how="inner"
    )
    clean = clean.merge(rider_costs, on="order_hour", how="inner").rename(
        columns={"rider_cost_per_order": "rider_cost"}
    )
    clean = clean.merge(
        refunds_agg, left_on="order_id", right_on="parent_order_id", how="left"
    ).drop(columns=["parent_order_id"])

    clean["refund_amount"] = clean["refund_amount"].fillna(0.0)
    clean["refund_count"] = clean["refund_count"].fillna(0).astype(int)
    clean["has_refund"] = clean["refund_count"] > 0
    clean["tenure_days_at_launch"] = (LAUNCH_TS - clean["signup_date"]).dt.days.astype(int)

    post_dates = pd.date_range("2026-09-28", "2026-11-22", freq="D")
    night_stores = stores.loc[stores["night_enabled"], ["store_id", "city"]].copy()
    cal = night_stores.assign(_k=1).merge(
        pd.DataFrame({"order_date_ist": post_dates, "_k": 1}), on="_k"
    ).drop(columns=["_k"])

    sn_counts = (
        clean.loc[clean["is_post_launch"] & clean["is_night"]]
        .groupby(["store_id", "order_date_ist"], as_index=False)
        .agg(store_night_orders=("order_id", "count"))
    )
    cal = cal.merge(sn_counts, on=["store_id", "order_date_ist"], how="left")
    cal["store_night_orders"] = cal["store_night_orders"].fillna(0).astype(int)
    cal["store_night_fixed_cost"] = night_fixed
    cal["night_store_cost_per_order"] = np.where(
        cal["store_night_orders"] > 0,
        night_fixed / cal["store_night_orders"].replace(0, np.nan),
        np.nan,
    )

    clean = clean.merge(
        cal[["store_id", "order_date_ist", "night_store_cost_per_order"]],
        on=["store_id", "order_date_ist"],
        how="left",
    )
    clean["night_store_cost"] = np.where(
        clean["is_post_launch"] & clean["is_night"],
        clean["night_store_cost_per_order"].fillna(0.0),
        0.0,
    )
    clean = clean.drop(columns=["night_store_cost_per_order"])

    clean["net_gmv"] = clean["gmv"] - clean["refund_amount"]
    clean["net_revenue"] = (
        gm_rate * (clean["gmv"] - clean["discount"]) + clean["delivery_fee"]
    )
    clean["packaging_cost"] = pkg_cost
    clean["variable_cm"] = (
        clean["net_revenue"] - clean["rider_cost"] - clean["packaging_cost"]
    )
    clean["full_cm"] = clean["variable_cm"] - clean["night_store_cost"]
    clean["cm_after_cash_refund"] = clean["full_cm"] - clean["refund_amount"]

    clean = clean.sort_values("created_at_ist").reset_index(drop=True)
    post = clean.loc[clean["is_post_launch"]].copy().reset_index(drop=True)

    total_store_nights = int(len(cal))
    zero_order_store_nights = int((cal["store_night_orders"] == 0).sum())
    unallocated_night_store_cost = float(
        cal.loc[cal["store_night_orders"] == 0, "store_night_fixed_cost"].sum()
    )
    total_night_store_fixed_cost = float(cal["store_night_fixed_cost"].sum())

    dq_summary = {
        "raw_rows": raw_rows,
        "raw_utc_rows": int(is_utc_raw.sum()),
        "utc_legacy_pos_pct": round(utc_legacy_share, 4),
        "raw_non_canonical_city_rows": int(is_non_canonical_city.sum()),
        "raw_trailing_whitespace_city_rows": int(has_trailing_ws.sum()),
        "trailing_whitespace_breakdown": trailing_ws_breakdown,
        "raw_city_variant_breakdown": raw_city_variant_breakdown,
        "unmapped_city_rows": unmapped_city_rows,
        "store_city_mismatches": store_city_mismatches,
        "duplicate_rows_removed": duplicate_rows_removed,
        "exact_full_row_dups": exact_full_row_dups,
        "disguised_dups": duplicate_rows_removed - exact_full_row_dups,
        "norm_exact_dups": norm_exact_dups,
        "disguised_breakdown": disguised_breakdown,
        "raw_test_rows": raw_test_rows,
        "dedup_test_rows": dedup_test_rows,
        "dedup_test_delivered": dedup_test_delivered,
        "dedup_test_cancelled": dedup_test_cancelled,
        "dedup_test_refunded": dedup_test_refunded,
        "test_customer_ids": sorted(test_dedup["customer_id"].unique().tolist()),
        "raw_non_test_refunds": raw_non_test_refunds,
        "dedup_non_test_refunds": dedup_non_test_refunds,
        "refund_unmatched": refund_unmatched,
        "refund_offset_hours_min": float(refund_offset_hours.min()),
        "refund_offset_hours_max": float(refund_offset_hours.max()),
        "refund_misattrib_pre_launch": refund_misattrib_pre,
        "refund_misattrib_day_to_night_all": refund_misattrib_day_to_night_all,
        "refund_misattrib_day_to_night_post": refund_misattrib_day_to_night_post,
        "refund_misattrib_night_to_day_post": refund_misattrib_night_to_day_post,
        "refund_misattrib_night_to_day": refund_misattrib_night_to_day,
        "raw_non_test_cancelled": raw_non_test_cancelled,
        "raw_cancelled_all": raw_cancelled_all,
        "dedup_non_test_cancelled": dedup_non_test_cancelled,
        "clean_delivered_total": int(len(clean)),
        "clean_delivered_pre": int((~clean["is_post_launch"]).sum()),
        "clean_delivered_post": int(len(post)),
        "clean_delivered_post_day": int((~post["is_night"]).sum()),
        "clean_delivered_post_night": int(post["is_night"].sum()),
        "total_store_nights": total_store_nights,
        "zero_order_store_nights": zero_order_store_nights,
        "unallocated_night_store_cost": unallocated_night_store_cost,
        "total_night_store_fixed_cost": total_night_store_fixed_cost,
        "night_enabled_stores": int(len(night_stores)),
        "night_days": int(len(post_dates)),
        "total_stores": int(len(stores)),
        "total_riders": int(len(riders)),
        "total_customers": int(len(customers)),
    }

    q12 = compute_questions_python(clean, post, experiment, dq_summary, unallocated_night_store_cost)

    return {
        "cost": cost,
        "dq": dq_summary,
        "questions": q12,
        "clean": clean,
        "post": post,
        "store_night_calendar": cal,
        "customers": customers,
        "experiment": experiment,
        "stores": stores,
        "riders": riders,
        "rider_costs": rider_costs,
    }


def compute_questions_python(
    clean: pd.DataFrame,
    post: pd.DataFrame,
    experiment: pd.DataFrame,
    dq: dict[str, Any],
    unallocated_night_store_cost: float = 0.0,
) -> dict[str, Any]:
    """Compute M3 Q1-Q12 answers using vectorized Pandas."""
    city_gmv = (
        post.groupby("city", as_index=False)
        .agg(
            net_gmv=("net_gmv", "sum"),
            gross_gmv=("gmv", "sum"),
            refunded_gmv=("refund_amount", "sum"),
        )
        .sort_values("net_gmv", ascending=False)
        .reset_index(drop=True)
    )
    city_gmv["rank"] = np.arange(1, len(city_gmv) + 1)

    night = post.loc[post["is_night"]]
    day = post.loc[~post["is_night"]]

    night_orders = int(len(night))
    day_orders = int(len(day))
    post_orders = int(len(post))

    night_cm_total = float(night["full_cm"].sum()) - unallocated_night_store_cost
    day_cm_total = float(day["full_cm"].sum())
    night_cm_cash_ref_total = (
        float(night["cm_after_cash_refund"].sum()) - unallocated_night_store_cost
    )
    day_cm_cash_ref_total = float(day["cm_after_cash_refund"].sum())

    city_night_cm = (
        night.groupby("city", as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            total_night_cm=("full_cm", "sum"),
        )
    )
    city_night_cm["cm_per_order"] = (
        city_night_cm["total_night_cm"] / city_night_cm["night_orders"]
    )
    city_night_cm = city_night_cm.sort_values("cm_per_order", ascending=True).reset_index(drop=True)
    city_night_cm["rank"] = np.arange(1, len(city_night_cm) + 1)

    buyer_counts = night.groupby("customer_id")["order_id"].count()
    night_buyers = int(len(buyer_counts))
    repeat_night_buyers = int((buyer_counts >= 2).sum())

    user_night = experiment[["customer_id", "experiment_group"]].merge(
        buyer_counts.rename("night_orders").reset_index(),
        on="customer_id",
        how="left",
    )
    user_night["night_orders"] = user_night["night_orders"].fillna(0).astype(int)
    grp = user_night.groupby("experiment_group").agg(
        users=("customer_id", "count"),
        orders=("night_orders", "sum"),
    )
    fd_users = int(grp.loc["free_delivery", "users"])
    fd_orders = int(grp.loc["free_delivery", "orders"])
    fd_rate = fd_orders / fd_users
    ct_users = int(grp.loc["control", "users"])
    ct_orders = int(grp.loc["control", "orders"])
    ct_rate = ct_orders / ct_users
    pct_lift = (fd_rate - ct_rate) / ct_rate * 100.0

    return {
        "q1_delivered_all_16w": int(len(clean)),
        "q2_net_gmv_by_city": city_gmv.to_dict(orient="records"),
        "q3_night_share_pct": night_orders / post_orders * 100.0,
        "q3_night_orders": night_orders,
        "q3_post_orders": post_orders,
        "q4_aov_night": float(night["gmv"].mean()),
        "q4_aov_day": float(day["gmv"].mean()),
        "q5_on_time_night_pct": float(night["is_on_time"].mean() * 100.0),
        "q5_on_time_night_num": int(night["is_on_time"].sum()),
        "q5_on_time_day_pct": float(day["is_on_time"].mean() * 100.0),
        "q5_on_time_day_num": int(day["is_on_time"].sum()),
        "q5_avg_promised_night": float(night["promised_minutes"].mean()),
        "q5_avg_promised_day": float(day["promised_minutes"].mean()),
        "q5_avg_delivered_night": float(night["delivered_minutes"].mean()),
        "q5_avg_delivered_day": float(day["delivered_minutes"].mean()),
        "q6_cm_per_order_night": night_cm_total / night_orders,
        "q6_cm_per_order_day": day_cm_total / day_orders,
        "q6_cm_total_night": night_cm_total,
        "q6_cm_total_day": day_cm_total,
        "q6_cm_cash_refund_night": night_cm_cash_ref_total / night_orders,
        "q6_cm_cash_refund_day": day_cm_cash_ref_total / day_orders,
        "q7_worst_city": str(city_night_cm.iloc[0]["city"]),
        "q7_worst_city_cm": float(city_night_cm.iloc[0]["cm_per_order"]),
        "q7_city_night_cm_ranking": city_night_cm.to_dict(orient="records"),
        "q8_night_repeat_rate_pct": repeat_night_buyers / night_buyers * 100.0,
        "q8_repeat_buyers": repeat_night_buyers,
        "q8_night_buyers": night_buyers,
        "q9_refund_rate_night_pct": float(night["refund_amount"].sum() / night["gmv"].sum() * 100.0),
        "q9_refund_rate_day_pct": float(day["refund_amount"].sum() / day["gmv"].sum() * 100.0),
        "q10_duplicates_removed": dq["duplicate_rows_removed"],
        "q11_raw_utc_rows": dq["raw_utc_rows"],
        "q12_fd_users": fd_users,
        "q12_fd_orders": fd_orders,
        "q12_fd_rate": fd_rate,
        "q12_ct_users": ct_users,
        "q12_ct_orders": ct_orders,
        "q12_ct_rate": ct_rate,
        "q12_diff": fd_rate - ct_rate,
        "q12_pct_lift": pct_lift,
    }


def run_duckdb_pipeline(root_dir: Path = ROOT_DIR) -> dict[str, Any]:
    """Execute sql/01_clean_pipeline.sql and sql/02_12_questions.sql via DuckDB."""
    con = duckdb.connect(database=":memory:")
    sql_clean = (root_dir / "sql" / "01_clean_pipeline.sql").read_text(encoding="utf-8")
    con.execute(sql_clean)

    dq_df = con.execute("SELECT * FROM v_data_quality_summary").df()
    dq = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v) for k, v in dq_df.iloc[0].to_dict().items()}

    sql_q = (root_dir / "sql" / "02_12_questions.sql").read_text(encoding="utf-8")
    statements = [
        stmt.strip()
        for stmt in sql_q.split(";")
        if stmt.strip() and any(
            line.strip() and not line.strip().startswith("--")
            for line in stmt.splitlines()
        )
    ]
    results = [con.execute(stmt).df() for stmt in statements]
    if len(results) != 12:
        raise RuntimeError(f"Expected 12 SQL query results, got {len(results)}")

    q1_df, q2_df, q3_df, q4_df, q5_df, q6_df, q7_df, q8_df, q9_df, q10_df, q11_df, q12_df = results

    q4_map = q4_df.set_index("daypart")
    q5_map = q5_df.set_index("daypart")
    q6_map = q6_df.set_index("daypart")
    q9_map = q9_df.set_index("daypart")

    questions = {
        "q1_delivered_all_16w": int(q1_df.iloc[0]["delivered_orders_all_16_weeks"]),
        "q2_net_gmv_by_city": [
            {
                "rank": int(row["city_rank"]),
                "city": str(row["city"]),
                "net_gmv": float(row["net_gmv_inr"]),
                "gross_gmv": float(row["gross_gmv_inr"]),
                "refunded_gmv": float(row["refunded_gmv_inr"]),
            }
            for _, row in q2_df.iterrows()
        ],
        "q3_night_share_pct": float(q3_df.iloc[0]["night_share_pct"]),
        "q3_night_orders": int(q3_df.iloc[0]["night_orders"]),
        "q3_post_orders": int(q3_df.iloc[0]["post_launch_orders"]),
        "q4_aov_night": float(q4_map.loc["Night", "aov_inr"]),
        "q4_aov_day": float(q4_map.loc["Day", "aov_inr"]),
        "q5_on_time_night_pct": float(q5_map.loc["Night", "on_time_pct"]),
        "q5_on_time_night_num": int(q5_map.loc["Night", "on_time_orders"]),
        "q5_on_time_day_pct": float(q5_map.loc["Day", "on_time_pct"]),
        "q5_on_time_day_num": int(q5_map.loc["Day", "on_time_orders"]),
        "q6_cm_per_order_night": float(q6_map.loc["Night", "cm_per_order_inr"]),
        "q6_cm_per_order_day": float(q6_map.loc["Day", "cm_per_order_inr"]),
        "q6_cm_total_night": float(q6_map.loc["Night", "total_cm_inr"]),
        "q6_cm_total_day": float(q6_map.loc["Day", "total_cm_inr"]),
        "q6_cm_cash_refund_night": float(q6_map.loc["Night", "cm_after_cash_refund_per_order_inr"]),
        "q6_cm_cash_refund_day": float(q6_map.loc["Day", "cm_after_cash_refund_per_order_inr"]),
        "q7_worst_city": str(q7_df.iloc[0]["city"]),
        "q7_worst_city_cm": float(q7_df.iloc[0]["night_cm_per_order_inr"]),
        "q7_city_night_cm_ranking": [
            {
                "rank": int(row["worst_rank"]),
                "city": str(row["city"]),
                "night_orders": int(row["night_orders"]),
                "cm_per_order": float(row["night_cm_per_order_inr"]),
                "total_night_cm": float(row["total_night_cm_inr"]),
            }
            for _, row in q7_df.iterrows()
        ],
        "q8_night_repeat_rate_pct": float(q8_df.iloc[0]["night_repeat_rate_pct"]),
        "q8_repeat_buyers": int(q8_df.iloc[0]["repeat_night_buyers"]),
        "q8_night_buyers": int(q8_df.iloc[0]["night_buyers"]),
        "q9_refund_rate_night_pct": float(q9_map.loc["Night", "refund_rate_pct"]),
        "q9_refund_rate_day_pct": float(q9_map.loc["Day", "refund_rate_pct"]),
        "q10_duplicates_removed": int(q10_df.iloc[0]["duplicate_rows_removed"]),
        "q11_raw_utc_rows": int(q11_df.iloc[0]["raw_utc_rows"]),
        "q12_fd_users": int(q12_df.iloc[0]["free_delivery_users"]),
        "q12_fd_orders": int(q12_df.iloc[0]["free_delivery_orders"]),
        "q12_fd_rate": float(q12_df.iloc[0]["free_delivery_rate"]),
        "q12_ct_users": int(q12_df.iloc[0]["control_users"]),
        "q12_ct_orders": int(q12_df.iloc[0]["control_orders"]),
        "q12_ct_rate": float(q12_df.iloc[0]["control_rate"]),
        "q12_diff": float(q12_df.iloc[0]["abs_diff"]),
        "q12_pct_lift": float(q12_df.iloc[0]["pct_lift"]),
    }

    hour_band_df = con.execute(
        """
        SELECT hour_band, COUNT(*) AS orders, SUM(full_cm)/COUNT(*) AS cm_per_order, SUM(full_cm) AS total_cm
        FROM v_clean_post_launch
        GROUP BY hour_band
        """
    ).df()
    city_exp_df = con.execute(
        """
        SELECT
            city, experiment_group, COUNT(*) AS orders,
            SUM(full_cm)/COUNT(*) AS cm_per_order,
            SUM(full_cm) AS total_cm,
            SUM(variable_cm)/COUNT(*) AS var_cm_per_order
        FROM v_clean_post_launch
        WHERE is_night = TRUE
        GROUP BY city, experiment_group
        ORDER BY city, experiment_group
        """
    ).df()
    con.close()

    return {
        "dq": dq,
        "questions": questions,
        "hour_band": hour_band_df.to_dict(orient="records"),
        "city_exp_night": city_exp_df.to_dict(orient="records"),
    }


def export_artifacts(py_res: dict[str, Any]) -> Path:
    """Save compact cleaned_post.parquet and initial metrics.json."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    parquet_cols = [
        "order_id",
        "customer_id",
        "store_id",
        "rider_id",
        "city",
        "night_enabled",
        "created_at_ist",
        "order_date_ist",
        "week_num",
        "dow_num",
        "day_of_week",
        "order_hour",
        "hour_band",
        "is_night",
        "source_system",
        "experiment_group",
        "gmv",
        "discount",
        "delivery_fee",
        "promo_code",
        "promised_minutes",
        "delivered_minutes",
        "is_on_time",
        "refund_amount",
        "has_refund",
        "net_gmv",
        "net_revenue",
        "rider_cost",
        "packaging_cost",
        "night_store_cost",
        "variable_cm",
        "full_cm",
        "cm_after_cash_refund",
    ]
    parquet_path = DATA_DIR / "cleaned_post.parquet"
    py_res["post"][parquet_cols].to_parquet(
        parquet_path, index=False, compression="zstd"
    )
    return parquet_path


def main() -> None:
    py_res = run_python_pipeline()
    parquet_path = export_artifacts(py_res)
    metrics_path = OUTPUTS_DIR / "metrics_base.json"
    payload = {
        "cost": py_res["cost"],
        "dq": py_res["dq"],
        "questions": py_res["questions"],
    }
    metrics_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    size_mb = parquet_path.stat().st_size / (1024 * 1024)
    print(f"Exported {parquet_path} ({size_mb:.2f} MB)")
    print(f"Clean delivered total: {py_res['dq']['clean_delivered_total']:,}")
    print(f"Post-launch orders: {py_res['dq']['clean_delivered_post']:,} (Day: {py_res['dq']['clean_delivered_post_day']:,}, Night: {py_res['dq']['clean_delivered_post_night']:,})")


if __name__ == "__main__":
    main()
