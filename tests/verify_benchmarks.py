"""Dual-engine independent verification suite: DuckDB SQL vs Vectorized Python vs Reference Benchmarks."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import compute_experiment_and_bonuses, compute_unit_economics
from src.pipeline import run_duckdb_pipeline, run_python_pipeline

FLOAT_TOL = 0.01
PCT_TOL = 0.01
FAILURES: list[str] = []
PASSED = 0


def check_exact(name: str, actual: int | str, expected: int | str) -> None:
    global PASSED
    if actual == expected:
        PASSED += 1
    else:
        FAILURES.append(f"[FAIL EXACT] {name}: actual={actual!r}, expected={expected!r}")


def check_close(name: str, actual: float, expected: float, tol: float = FLOAT_TOL) -> None:
    global PASSED
    if actual is not None and not math.isnan(actual) and abs(actual - expected) <= tol:
        PASSED += 1
    else:
        FAILURES.append(
            f"[FAIL FLOAT] {name}: actual={actual:.6f}, expected={expected:.6f}, diff={abs(actual-expected):.6f}, tol={tol}"
        )


def main() -> int:
    print("Running DuckDB SQL pipeline...")
    duck = run_duckdb_pipeline(ROOT)
    print("Running independent vectorized Python pipeline...")
    py = run_python_pipeline(ROOT / "data")
    ue = compute_unit_economics(py)
    eb = compute_experiment_and_bonuses(py)

    # ------------------------------------------------------------------
    # 1. Dual-Engine Parity: DuckDB SQL == Python (M1 DQ + M3 Q1-Q12)
    # ------------------------------------------------------------------
    dq_int_keys = [
        "raw_rows",
        "raw_utc_rows",
        "raw_non_canonical_city_rows",
        "raw_trailing_whitespace_city_rows",
        "unmapped_city_rows",
        "store_city_mismatches",
        "duplicate_rows_removed",
        "exact_full_row_dups",
        "disguised_dups",
        "raw_test_rows",
        "dedup_test_rows",
        "dedup_test_delivered",
        "dedup_test_cancelled",
        "dedup_test_refunded",
        "raw_non_test_refunds",
        "dedup_non_test_refunds",
        "raw_non_test_cancelled",
        "raw_cancelled_all",
        "dedup_non_test_cancelled",
        "clean_delivered_total",
        "clean_delivered_pre",
        "clean_delivered_post",
        "clean_delivered_post_day",
        "clean_delivered_post_night",
        "total_store_nights",
        "zero_order_store_nights",
        "refund_misattrib_pre_launch",
        "refund_misattrib_day_to_night_all",
        "refund_misattrib_day_to_night_post",
        "refund_misattrib_night_to_day_post",
    ]
    for k in dq_int_keys:
        check_exact(f"Parity DQ.{k}", int(duck["dq"][k]), int(py["dq"][k]))
    check_close(
        "Parity DQ.total_night_store_fixed_cost",
        float(duck["dq"]["total_night_store_fixed_cost"]),
        float(py["dq"]["total_night_store_fixed_cost"]),
    )

    q_int_keys = [
        "q1_delivered_all_16w",
        "q3_night_orders",
        "q3_post_orders",
        "q5_on_time_night_num",
        "q5_on_time_day_num",
        "q8_repeat_buyers",
        "q8_night_buyers",
        "q10_duplicates_removed",
        "q11_raw_utc_rows",
        "q12_fd_users",
        "q12_fd_orders",
        "q12_ct_users",
        "q12_ct_orders",
    ]
    for k in q_int_keys:
        check_exact(f"Parity Q.{k}", int(duck["questions"][k]), int(py["questions"][k]))
    check_exact("Parity Q.q7_worst_city", duck["questions"]["q7_worst_city"], py["questions"]["q7_worst_city"])

    q_float_keys = [
        "q3_night_share_pct",
        "q4_aov_night",
        "q4_aov_day",
        "q5_on_time_night_pct",
        "q5_on_time_day_pct",
        "q6_cm_per_order_night",
        "q6_cm_per_order_day",
        "q6_cm_total_night",
        "q6_cm_total_day",
        "q6_cm_cash_refund_night",
        "q6_cm_cash_refund_day",
        "q7_worst_city_cm",
        "q8_night_repeat_rate_pct",
        "q9_refund_rate_night_pct",
        "q9_refund_rate_day_pct",
        "q12_fd_rate",
        "q12_ct_rate",
        "q12_diff",
        "q12_pct_lift",
    ]
    for k in q_float_keys:
        check_close(f"Parity Q.{k}", float(duck["questions"][k]), float(py["questions"][k]), tol=0.005)

    for d_row, p_row in zip(duck["questions"]["q2_net_gmv_by_city"], py["questions"]["q2_net_gmv_by_city"]):
        check_exact(f"Parity Q2 city {p_row['city']} rank", d_row["rank"], p_row["rank"])
        check_exact(f"Parity Q2 city name", d_row["city"], p_row["city"])
        check_close(f"Parity Q2 {p_row['city']} net_gmv", d_row["net_gmv"], p_row["net_gmv"], tol=0.01)

    for d_row, p_row in zip(duck["questions"]["q7_city_night_cm_ranking"], py["questions"]["q7_city_night_cm_ranking"]):
        check_exact(f"Parity Q7 city name", d_row["city"], p_row["city"])
        check_exact(f"Parity Q7 {p_row['city']} orders", d_row["night_orders"], p_row["night_orders"])
        check_close(f"Parity Q7 {p_row['city']} cm_per_order", d_row["cm_per_order"], p_row["cm_per_order"], tol=0.001)

    # Hour band & city x experiment parity (DuckDB vs Python)
    d_hb = {r["hour_band"]: r for r in duck["hour_band"]}
    for p_row in ue["by_hour_band"]:
        band = p_row["hour_band"]
        check_exact(f"Parity HB.{band}.orders", int(d_hb[band]["orders"]), int(p_row["orders"]))
        check_close(f"Parity HB.{band}.cm_per_order", float(d_hb[band]["cm_per_order"]), float(p_row["full_cm_per_order"]), tol=0.005)

    d_ce = {(r["city"], r["experiment_group"]): r for r in duck["city_exp_night"]}
    for p_row in ue["by_city_experiment"]:
        key = (p_row["city"], p_row["experiment_group"])
        check_exact(f"Parity CE.{key}.orders", int(d_ce[key]["orders"]), int(p_row["orders"]))
        check_close(f"Parity CE.{key}.full_cm", float(d_ce[key]["cm_per_order"]), float(p_row["full_cm_per_order"]), tol=0.005)
        check_close(f"Parity CE.{key}.total_cm", float(d_ce[key]["total_cm"]), float(p_row["total_full_cm"]), tol=0.02)

    # ------------------------------------------------------------------
    # 2. M1 Data Quality Funnel vs Reference Benchmarks
    # ------------------------------------------------------------------
    dq = py["dq"]
    check_exact("Ref M1 raw_rows", dq["raw_rows"], 340249)
    check_exact("Ref M1 raw_utc_rows", dq["raw_utc_rows"], 102224)
    check_close("Ref M1 utc_legacy_pos_pct", dq["utc_legacy_pos_pct"], 100.0)
    check_exact("Ref M1 raw_non_canonical_city_rows", dq["raw_non_canonical_city_rows"], 102359)
    check_exact("Ref M1 trailing_ws_city_rows", dq["raw_trailing_whitespace_city_rows"], 20665)
    check_exact("Ref M1 trailing_ws bengaluru", dq["trailing_whitespace_breakdown"]["'bengaluru '"], 11624)
    check_exact("Ref M1 trailing_ws hyderabad", dq["trailing_whitespace_breakdown"]["'hyderabad '"], 9041)
    check_exact("Ref M1 unmapped_city_rows", dq["unmapped_city_rows"], 0)
    check_exact("Ref M1 store_city_mismatches", dq["store_city_mismatches"], 0)
    check_exact("Ref M1 duplicate_rows_removed", dq["duplicate_rows_removed"], 3702)
    check_exact("Ref M1 exact_full_row_dups", dq["exact_full_row_dups"], 1133)
    check_exact("Ref M1 disguised_dups", dq["disguised_dups"], 2569)
    check_exact("Ref M1 norm_exact_dups", dq["norm_exact_dups"], 3702)
    check_exact("Ref M1 raw_test_rows", dq["raw_test_rows"], 917)
    check_exact("Ref M1 dedup_test_rows", dq["dedup_test_rows"], 900)
    check_exact("Ref M1 dedup_test_delivered", dq["dedup_test_delivered"], 870)
    check_exact("Ref M1 dedup_test_cancelled", dq["dedup_test_cancelled"], 30)
    check_exact("Ref M1 dedup_test_refunded", dq["dedup_test_refunded"], 0)
    check_exact("Ref M1 raw_non_test_refunds", dq["raw_non_test_refunds"], 10128)
    check_exact("Ref M1 dedup_non_test_refunds", dq["dedup_non_test_refunds"], 10005)
    check_exact("Ref M1 refund_unmatched", dq["refund_unmatched"], 0)
    check_exact("Ref M1 refund_misattrib_pre_launch", dq["refund_misattrib_pre_launch"], 33)
    check_exact("Ref M1 refund_misattrib_day_to_night_post", dq["refund_misattrib_day_to_night_post"], 1459)
    check_exact("Ref M1 refund_misattrib_night_to_day_post", dq["refund_misattrib_night_to_day_post"], 1357)
    check_exact("Ref M1 raw_cancelled_all", dq["raw_cancelled_all"], 8793)
    check_exact("Ref M1 dedup_non_test_cancelled", dq["dedup_non_test_cancelled"], 8661)
    check_exact("Ref M1 clean_delivered_total", dq["clean_delivered_total"], 316981)
    check_exact("Ref M1 clean_delivered_pre", dq["clean_delivered_pre"], 143255)
    check_exact("Ref M1 clean_delivered_post", dq["clean_delivered_post"], 173726)
    check_exact("Ref M1 clean_delivered_post_day", dq["clean_delivered_post_day"], 144383)
    check_exact("Ref M1 clean_delivered_post_night", dq["clean_delivered_post_night"], 29343)
    check_exact("Ref M1 total_store_nights", dq["total_store_nights"], 896)
    check_exact("Ref M1 zero_order_store_nights", dq["zero_order_store_nights"], 0)
    check_close("Ref M1 total_night_store_fixed_cost", dq["total_night_store_fixed_cost"], 2060800.0)

    # ------------------------------------------------------------------
    # 3. M3 Q1-Q12 vs Reference Benchmarks
    # ------------------------------------------------------------------
    q = py["questions"]
    check_exact("Ref Q1", q["q1_delivered_all_16w"], 316981)
    expected_q2 = [
        ("Bengaluru", 32123771.74),
        ("Mumbai", 29164027.49),
        ("Gurugram", 17017372.66),
        ("Hyderabad", 16815852.52),
    ]
    for row, (city, val) in zip(q["q2_net_gmv_by_city"], expected_q2):
        check_exact(f"Ref Q2 city {city}", row["city"], city)
        check_close(f"Ref Q2 {city} net_gmv", row["net_gmv"], val, tol=0.01)

    check_close("Ref Q3 night_share_pct", q["q3_night_share_pct"], 16.89, tol=PCT_TOL)
    check_close("Ref Q4 aov_night", q["q4_aov_night"], 475.08)
    check_close("Ref Q4 aov_day", q["q4_aov_day"], 575.30)
    check_close("Ref Q5 on_time_night_pct", q["q5_on_time_night_pct"], 80.31, tol=PCT_TOL)
    check_exact("Ref Q5 on_time_night_num", q["q5_on_time_night_num"], 23566)
    check_close("Ref Q5 on_time_day_pct", q["q5_on_time_day_pct"], 66.58, tol=PCT_TOL)
    check_exact("Ref Q5 on_time_day_num", q["q5_on_time_day_num"], 96136)
    check_close("Ref Q6 cm_night", q["q6_cm_per_order_night"], -21.52)
    check_close("Ref Q6 cm_day", q["q6_cm_per_order_day"], 97.17)
    check_close("Ref Q6 cm_total_night", q["q6_cm_total_night"], -631513.43, tol=0.02)
    check_close("Ref Q6 cm_cash_refund_night", q["q6_cm_cash_refund_night"], -34.44)
    check_close("Ref Q6 cm_cash_refund_day", q["q6_cm_cash_refund_day"], 86.76)
    check_exact("Ref Q7 worst_city", q["q7_worst_city"], "Hyderabad")
    q7_map = {r["city"]: r["cm_per_order"] for r in q["q7_city_night_cm_ranking"]}
    check_close("Ref Q7 Hyderabad", q7_map["Hyderabad"], -52.14)
    check_close("Ref Q7 Gurugram", q7_map["Gurugram"], -50.65)
    check_close("Ref Q7 Mumbai", q7_map["Mumbai"], -9.41)
    check_close("Ref Q7 Bengaluru", q7_map["Bengaluru"], -1.77)
    check_close("Ref Q8 repeat_rate_pct", q["q8_night_repeat_rate_pct"], 85.72, tol=PCT_TOL)
    check_exact("Ref Q8 repeat_buyers", q["q8_repeat_buyers"], 7687)
    check_exact("Ref Q8 night_buyers", q["q8_night_buyers"], 8968)
    check_close("Ref Q9 refund_rate_night_pct", q["q9_refund_rate_night_pct"], 2.72, tol=PCT_TOL)
    check_close("Ref Q9 refund_rate_day_pct", q["q9_refund_rate_day_pct"], 1.81, tol=PCT_TOL)
    check_exact("Ref Q10 duplicates", q["q10_duplicates_removed"], 3702)
    check_exact("Ref Q11 raw_utc_rows", q["q11_raw_utc_rows"], 102224)
    check_close("Ref Q12 fd_rate", q["q12_fd_rate"], 0.7467, tol=0.0001)
    check_close("Ref Q12 ct_rate", q["q12_ct_rate"], 0.6501, tol=0.0001)
    check_close("Ref Q12 pct_lift", q["q12_pct_lift"], 14.8550, tol=0.01)
    check_close("Ref Q12 diff", q["q12_diff"], 0.0966, tol=0.0002)

    # ------------------------------------------------------------------
    # 4. M2 Unit Economics Detail
    # ------------------------------------------------------------------
    hb_map = {r["hour_band"]: r["full_cm_per_order"] for r in ue["by_hour_band"]}
    check_close("Ref M2 Morning CM", hb_map["Morning (06-12)"], 97.61)
    check_close("Ref M2 Afternoon CM", hb_map["Afternoon (12-18)"], 98.42)
    check_close("Ref M2 Evening CM", hb_map["Evening (18-22)"], 97.77)
    check_close("Ref M2 Late Day CM", hb_map["Late Day (22-24)"], 90.02)
    check_close("Ref M2 Night CM", hb_map["Night (00-04)"], -21.52)

    ce_map = {(r["city"], r["experiment_group"]): r for r in ue["by_city_experiment"]}
    expected_ce = [
        ("Bengaluru", "control", 10.58, 50076.0, 45.0),
        ("Bengaluru", "free_delivery", -12.72, -67891.0, 45.0),
        ("Mumbai", "control", 4.31, 17513.0, 40.1),
        ("Mumbai", "free_delivery", -20.78, -101935.0, 40.1),
        ("Gurugram", "control", -37.14, -88580.0, 23.4),
        ("Gurugram", "free_delivery", -61.95, -176800.0, 23.4),
        ("Hyderabad", "control", -38.24, -92000.0, 22.6),
        ("Hyderabad", "free_delivery", -64.74, -171896.0, 22.6),
    ]
    for city, grp, cm_po, tot_cm, dens in expected_ce:
        r = ce_map[(city, grp)]
        check_close(f"Ref M2 {city} {grp} cm/ord", r["full_cm_per_order"], cm_po, tol=0.01)
        check_close(f"Ref M2 {city} {grp} total_cm", r["total_full_cm"], tot_cm, tol=1.0)
        check_close(f"Ref M2 {city} density", r["orders_per_store_night"], dens, tol=0.1)

    check_close("Ref M2 ctrl var_cm", ue["breakeven"]["ctrl_var_cm_per_order"], 61.99)
    check_close("Ref M2 fd var_cm", ue["breakeven"]["fd_var_cm_per_order"], 37.26)
    check_close("Ref M2 var_cm_drop_pct", ue["breakeven"]["var_cm_drop_pct"], -39.89, tol=0.02)
    check_close("Ref M2 be_orders_ctrl", ue["breakeven"]["breakeven_orders_ctrl"], 37.11, tol=0.02)

    # ------------------------------------------------------------------
    # 5. M4 Experiment Statistical Readout
    # ------------------------------------------------------------------
    exp = eb["experiment"]
    check_exact("Ref M4 SRM ctrl", exp["srm"]["control_users"], 20902)
    check_exact("Ref M4 SRM fd", exp["srm"]["free_delivery_users"], 21098)
    check_close("Ref M4 SRM chi2", exp["srm"]["chi2"], 0.9147, tol=0.005)
    check_close("Ref M4 SRM p", exp["srm"]["p_value"], 0.339, tol=0.005)
    check_close("Ref M4 City chi2", exp["city_balance"]["chi2"], 2.4062, tol=0.005)
    check_close("Ref M4 City p", exp["city_balance"]["p_value"], 0.492, tol=0.005)

    pb = exp["pre_balance"]
    check_close("Ref M4 pre_orders ctrl", pb["pre_orders"]["mean_ctrl"], 3.4141, tol=0.001)
    check_close("Ref M4 pre_orders fd", pb["pre_orders"]["mean_fd"], 3.4076, tol=0.001)
    check_close("Ref M4 pre_orders p", pb["pre_orders"]["p_value"], 0.826, tol=0.005)
    check_close("Ref M4 pre_gmv ctrl", pb["pre_gmv"]["mean_ctrl"], 1972.91, tol=0.01)
    check_close("Ref M4 pre_gmv fd", pb["pre_gmv"]["mean_fd"], 1961.78, tol=0.01)
    check_close("Ref M4 pre_gmv p", pb["pre_gmv"]["p_value"], 0.534, tol=0.005)
    check_close("Ref M4 tenure ctrl", pb["tenure_days"]["mean_ctrl"], 256.57, tol=0.01)
    check_close("Ref M4 tenure fd", pb["tenure_days"]["mean_fd"], 253.62, tol=0.01)
    check_close("Ref M4 tenure p", pb["tenure_days"]["p_value"], 0.0088, tol=0.0005)

    oc = exp["outcomes"]
    check_close("Ref M4 conv fd", oc["night_conversion"]["rate_fd"], 21.53, tol=0.01)
    check_close("Ref M4 conv ctrl", oc["night_conversion"]["rate_ctrl"], 21.18, tol=0.01)
    check_close("Ref M4 conv p", oc["night_conversion"]["p_value"], 0.377, tol=0.005)
    check_close("Ref M4 orders/user diff", oc["night_orders_per_user"]["diff"], 0.0966, tol=0.0005)
    check_close("Ref M4 orders/buyer fd", oc["night_orders_per_buyer"]["mean_fd"], 3.4685, tol=0.001)
    check_close("Ref M4 orders/buyer ctrl", oc["night_orders_per_buyer"]["mean_ctrl"], 3.0703, tol=0.001)
    check_close("Ref M4 repeat fd", oc["night_repeat_per_buyer"]["rate_fd"], 88.11, tol=0.01)
    check_close("Ref M4 repeat ctrl", oc["night_repeat_per_buyer"]["rate_ctrl"], 83.26, tol=0.01)
    check_close("Ref M4 AOV fd", oc["night_aov"]["mean_fd"], 475.54, tol=0.01)
    check_close("Ref M4 AOV ctrl", oc["night_aov"]["mean_ctrl"], 474.54, tol=0.01)
    check_close("Ref M4 AOV p", oc["night_aov"]["p_value"], 0.707, tol=0.005)
    check_close("Ref M4 var_cm/user fd", oc["night_var_cm_per_user"]["mean_fd"], 27.82, tol=0.01)
    check_close("Ref M4 var_cm/user ctrl", oc["night_var_cm_per_user"]["mean_ctrl"], 40.30, tol=0.01)
    check_close("Ref M4 full_cm/user fd", oc["night_full_cm_per_user"]["mean_fd"], -24.58, tol=0.01)
    check_close("Ref M4 full_cm/user ctrl", oc["night_full_cm_per_user"]["mean_ctrl"], -5.41, tol=0.01)
    check_close("Ref M4 day_orders/user fd", oc["day_orders_per_user_itt"]["mean_fd"], 3.4539, tol=0.001)
    check_close("Ref M4 day_orders/user ctrl", oc["day_orders_per_user_itt"]["mean_ctrl"], 3.4213, tol=0.001)
    check_close("Ref M4 day_orders/user p", oc["day_orders_per_user_itt"]["p_value"], 0.275, tol=0.005)
    check_close("Ref M4 total_cm/user fd", oc["total_cm_per_user"]["mean_fd"], 311.97, tol=0.01)
    check_close("Ref M4 total_cm/user ctrl", oc["total_cm_per_user"]["mean_ctrl"], 326.13, tol=0.01)
    check_close("Ref M4 total_cm/user diff", oc["total_cm_per_user"]["diff"], -14.16, tol=0.01)

    expected_wk_lifts = [
        (9, 36.57, 0.1084, 0.0794),
        (10, 27.19, 0.1003, 0.0789),
        (11, 12.05, 0.0954, 0.0851),
        (12, 14.42, 0.0904, 0.0790),
        (13, 10.19, 0.0883, 0.0801),
        (14, 12.51, 0.0917, 0.0815),
        (15, 7.47, 0.0880, 0.0819),
        (16, -0.03, 0.0842, 0.0843),
    ]
    wk_map = {r["week_num"]: r for r in exp["weekly_novelty_decay"]}
    for wk, lift, r_fd, r_ct in expected_wk_lifts:
        row = wk_map[wk]
        check_close(f"Ref M4 Wk{wk} lift%", row["pct_lift"], lift, tol=0.02)
        check_close(f"Ref M4 Wk{wk} fd_rate", row["rate_fd"], r_fd, tol=0.0005)
        check_close(f"Ref M4 Wk{wk} ct_rate", row["rate_ctrl"], r_ct, tol=0.0005)

    # ------------------------------------------------------------------
    # 6. Bonus #1 & #2 Benchmarks
    # ------------------------------------------------------------------
    b1 = eb["bonus1_did"]
    check_close("Ref B1 pre nb", b1["did_pre_day_orders"]["mean_fd"], 3.4539, tol=0.001)
    check_close("Ref B1 pre do", b1["did_pre_day_orders"]["mean_ctrl"], 3.3991, tol=0.001)
    check_close("Ref B1 pre p", b1["did_pre_day_orders"]["p_value"], 0.130, tol=0.005)
    check_close("Ref B1 post nb", b1["did_post_day_orders"]["mean_fd"], 3.4391, tol=0.001)
    check_close("Ref B1 post do", b1["did_post_day_orders"]["mean_ctrl"], 3.4373, tol=0.001)
    check_close("Ref B1 post p", b1["did_post_day_orders"]["p_value"], 0.960, tol=0.005)
    check_close("Ref B1 DiD diff", b1["did_post_minus_pre"]["diff"], -0.0530, tol=0.001)
    check_close("Ref B1 DiD p", b1["did_post_minus_pre"]["p_value"], 0.089, tol=0.005)

    b2 = eb["bonus2_forecast"]
    check_close("Ref B2 weekly_forecast", b2["weekly_forecast"], 3605.17, tol=0.1)
    check_close("Ref B2 four_week_total", b2["four_week_total"], 14420.67, tol=0.1)
    b2_city = {r["city"]: r["four_week_total"] for r in b2["city_breakdown"]}
    check_close("Ref B2 Bengaluru 4w", b2_city["Bengaluru"], 4920.67, tol=0.1)
    check_close("Ref B2 Mumbai 4w", b2_city["Mumbai"], 4416.67, tol=0.1)
    check_close("Ref B2 Gurugram 4w", b2_city["Gurugram"], 2606.67, tol=0.1)
    check_close("Ref B2 Hyderabad 4w", b2_city["Hyderabad"], 2476.67, tol=0.1)

    print(f"\nVerification Summary: {PASSED} PASSED | {len(FAILURES)} FAILED")
    if FAILURES:
        for msg in FAILURES:
            print(msg)
        return 1
    print("ALL DUAL-ENGINE PARITY & REFERENCE BENCHMARK ASSERTIONS PASSED 100%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
