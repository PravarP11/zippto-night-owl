-- Zippto Night Owl: DuckDB Cleaning, Normalization, Deduplication & Enrichment Pipeline
-- Reads raw CSV/JSON from data/ and creates reusable views/tables with zero hardcoded cost parameters.

CREATE OR REPLACE TABLE cost_params AS
SELECT
    CAST(gross_margin_on_goods AS DOUBLE) AS gross_margin_on_goods,
    CAST(packaging_cost_per_order AS DOUBLE) AS packaging_cost_per_order,
    CAST(night_store_cost_per_store_per_night_inr AS DOUBLE) AS night_store_cost_per_store_per_night
FROM read_json_auto('data/cost_sheet.json');

CREATE OR REPLACE TABLE raw_orders AS
SELECT
    order_id,
    customer_id,
    store_id,
    rider_id,
    city AS city_raw,
    created_at AS created_at_raw,
    source_system,
    status,
    CAST(gmv AS DOUBLE) AS gmv,
    CAST(discount AS DOUBLE) AS discount,
    CAST(delivery_fee AS DOUBLE) AS delivery_fee,
    NULLIF(TRIM(COALESCE(promo_code, '')), '') AS promo_code,
    CAST(promised_minutes AS INTEGER) AS promised_minutes,
    TRY_CAST(delivered_minutes AS DOUBLE) AS delivered_minutes,
    CAST(is_test AS BOOLEAN) AS is_test
FROM read_csv('data/orders.csv', all_varchar = true, header = true, nullstr = '');

CREATE OR REPLACE TABLE dim_customers AS
SELECT
    customer_id,
    TRIM(city) AS customer_city,
    CAST(signup_date AS DATE) AS signup_date
FROM read_csv('data/customers.csv', header = true);

CREATE OR REPLACE TABLE dim_stores AS
SELECT
    store_id,
    TRIM(city) AS store_city,
    CAST(night_enabled AS BOOLEAN) AS night_enabled
FROM read_csv('data/stores.csv', header = true);

CREATE OR REPLACE TABLE dim_riders AS
SELECT
    rider_id,
    TRIM(city) AS rider_city
FROM read_csv('data/riders.csv', header = true);

CREATE OR REPLACE TABLE dim_experiment AS
SELECT
    customer_id,
    TRIM(experiment_group) AS experiment_group,
    CAST(assigned_at AS DATE) AS assigned_at
FROM read_csv('data/experiment_assignment.csv', header = true);

CREATE OR REPLACE TABLE dim_rider_cost AS
SELECT
    CAST(hour AS INTEGER) AS order_hour,
    CAST(rider_cost_per_order AS DOUBLE) AS rider_cost_per_order
FROM read_csv('data/cost_rider_by_hour.csv', header = true);

CREATE OR REPLACE VIEW v_orders_normalized AS
SELECT
    o.order_id,
    o.customer_id,
    o.store_id,
    o.rider_id,
    o.city_raw,
    CASE LOWER(TRIM(o.city_raw))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr' THEN 'Bengaluru'
        WHEN 'mumbai' THEN 'Mumbai'
        WHEN 'bombay' THEN 'Mumbai'
        WHEN 'gurugram' THEN 'Gurugram'
        WHEN 'gurgaon' THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd' THEN 'Hyderabad'
        ELSE NULL
    END AS city,
    o.city_raw <> CASE LOWER(TRIM(o.city_raw))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr' THEN 'Bengaluru'
        WHEN 'mumbai' THEN 'Mumbai'
        WHEN 'bombay' THEN 'Mumbai'
        WHEN 'gurugram' THEN 'Gurugram'
        WHEN 'gurgaon' THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd' THEN 'Hyderabad'
        ELSE ''
    END AS is_non_canonical_city,
    o.city_raw <> TRIM(o.city_raw) AS has_trailing_whitespace,
    o.created_at_raw,
    ENDS_WITH(o.created_at_raw, 'Z') AS is_utc_raw,
    CASE
        WHEN ENDS_WITH(o.created_at_raw, 'Z') THEN
            CAST(strptime(REPLACE(RTRIM(o.created_at_raw, 'Z'), 'T', ' '), '%Y-%m-%d %H:%M:%S') AS TIMESTAMP)
            + INTERVAL '5 hours 30 minutes'
        ELSE
            CAST(strptime(REPLACE(o.created_at_raw, 'T', ' '), '%Y-%m-%d %H:%M:%S') AS TIMESTAMP)
    END AS created_at_ist,
    o.source_system,
    o.status,
    o.gmv,
    o.discount,
    o.delivery_fee,
    o.promo_code,
    o.promised_minutes,
    o.delivered_minutes,
    o.is_test
FROM raw_orders o;

CREATE OR REPLACE TABLE orders_dedup AS
SELECT
    order_id,
    customer_id,
    store_id,
    rider_id,
    city_raw,
    city,
    is_non_canonical_city,
    has_trailing_whitespace,
    created_at_raw,
    is_utc_raw,
    created_at_ist,
    source_system,
    status,
    gmv,
    discount,
    delivery_fee,
    promo_code,
    promised_minutes,
    delivered_minutes,
    is_test
FROM (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY CASE WHEN source_system = 'app' THEN 0 ELSE 1 END,
                     is_non_canonical_city::INTEGER,
                     created_at_raw
        ) AS rn
    FROM v_orders_normalized
)
WHERE rn = 1;

CREATE OR REPLACE TABLE refunds_linked AS
SELECT
    r.order_id AS refund_order_id,
    REGEXP_REPLACE(r.order_id, '-R$', '') AS parent_order_id,
    r.created_at_ist AS refund_created_at_ist,
    ABS(r.gmv) AS refund_gmv,
    r.gmv AS refund_gmv_signed,
    r.is_test AS refund_is_test
FROM orders_dedup r
WHERE r.status = 'REFUNDED'
  AND r.is_test = FALSE;

CREATE OR REPLACE TABLE refunds_by_parent AS
SELECT
    parent_order_id,
    COUNT(*) AS refund_count,
    SUM(refund_gmv) AS refund_amount,
    MIN(refund_created_at_ist) AS refund_created_at_ist
FROM refunds_linked
GROUP BY parent_order_id;

CREATE OR REPLACE TABLE store_night_calendar AS
WITH dates AS (
    SELECT CAST(gs AS DATE) AS order_date_ist
    FROM generate_series(DATE '2026-09-28', DATE '2026-11-22', INTERVAL 1 DAY) AS t(gs)
),
night_stores AS (
    SELECT store_id, store_city AS city
    FROM dim_stores
    WHERE night_enabled = TRUE
),
night_order_counts AS (
    SELECT
        d.store_id,
        CAST(d.created_at_ist AS DATE) AS order_date_ist,
        COUNT(*) AS store_night_orders
    FROM orders_dedup d
    WHERE d.status = 'DELIVERED'
      AND d.is_test = FALSE
      AND d.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
      AND EXTRACT(HOUR FROM d.created_at_ist) IN (0, 1, 2, 3)
    GROUP BY 1, 2
)
SELECT
    s.store_id,
    s.city,
    dt.order_date_ist,
    COALESCE(n.store_night_orders, 0) AS store_night_orders,
    p.night_store_cost_per_store_per_night AS store_night_fixed_cost,
    CASE
        WHEN COALESCE(n.store_night_orders, 0) > 0
            THEN p.night_store_cost_per_store_per_night / n.store_night_orders
        ELSE NULL
    END AS night_store_cost_per_order
FROM night_stores s
CROSS JOIN dates dt
CROSS JOIN cost_params p
LEFT JOIN night_order_counts n
    ON s.store_id = n.store_id
   AND dt.order_date_ist = n.order_date_ist;

CREATE OR REPLACE TABLE clean_delivered_orders AS
SELECT
    d.order_id,
    d.customer_id,
    d.store_id,
    d.rider_id,
    d.city,
    st.night_enabled,
    d.created_at_ist,
    CAST(d.created_at_ist AS DATE) AS order_date_ist,
    CAST(FLOOR(DATEDIFF('day', DATE '2026-08-03', CAST(d.created_at_ist AS DATE)) / 7) + 1 AS INTEGER) AS week_num,
    DAYOFWEEK(d.created_at_ist) AS dow_num,
    DAYNAME(d.created_at_ist) AS day_of_week,
    EXTRACT(HOUR FROM d.created_at_ist)::INTEGER AS order_hour,
    CASE
        WHEN EXTRACT(HOUR FROM d.created_at_ist) IN (0, 1, 2, 3) THEN 'Night (00-04)'
        WHEN EXTRACT(HOUR FROM d.created_at_ist) BETWEEN 6 AND 11 THEN 'Morning (06-12)'
        WHEN EXTRACT(HOUR FROM d.created_at_ist) BETWEEN 12 AND 17 THEN 'Afternoon (12-18)'
        WHEN EXTRACT(HOUR FROM d.created_at_ist) BETWEEN 18 AND 21 THEN 'Evening (18-22)'
        WHEN EXTRACT(HOUR FROM d.created_at_ist) IN (22, 23) THEN 'Late Day (22-24)'
        ELSE 'Early (04-06)'
    END AS hour_band,
    d.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00' AS is_post_launch,
    EXTRACT(HOUR FROM d.created_at_ist) IN (0, 1, 2, 3) AS is_night,
    d.source_system,
    ex.experiment_group,
    c.signup_date,
    DATEDIFF('day', c.signup_date, DATE '2026-09-28') AS tenure_days_at_launch,
    d.gmv,
    d.discount,
    d.delivery_fee,
    COALESCE(d.promo_code, 'NONE') AS promo_code,
    d.promised_minutes,
    d.delivered_minutes,
    d.delivered_minutes <= d.promised_minutes AS is_on_time,
    COALESCE(rf.refund_amount, 0.0) AS refund_amount,
    COALESCE(rf.refund_count, 0) > 0 AS has_refund,
    rf.refund_created_at_ist,
    d.gmv - COALESCE(rf.refund_amount, 0.0) AS net_gmv,
    cp.gross_margin_on_goods * (d.gmv - d.discount) + d.delivery_fee AS net_revenue,
    rc.rider_cost_per_order AS rider_cost,
    cp.packaging_cost_per_order AS packaging_cost,
    CASE
        WHEN d.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
         AND EXTRACT(HOUR FROM d.created_at_ist) IN (0, 1, 2, 3)
            THEN COALESCE(snc.night_store_cost_per_order, 0.0)
        ELSE 0.0
    END AS night_store_cost,
    (cp.gross_margin_on_goods * (d.gmv - d.discount) + d.delivery_fee)
        - rc.rider_cost_per_order
        - cp.packaging_cost_per_order AS variable_cm,
    (cp.gross_margin_on_goods * (d.gmv - d.discount) + d.delivery_fee)
        - rc.rider_cost_per_order
        - cp.packaging_cost_per_order
        - CASE
            WHEN d.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
             AND EXTRACT(HOUR FROM d.created_at_ist) IN (0, 1, 2, 3)
                THEN COALESCE(snc.night_store_cost_per_order, 0.0)
            ELSE 0.0
          END AS full_cm,
    (cp.gross_margin_on_goods * (d.gmv - d.discount) + d.delivery_fee)
        - rc.rider_cost_per_order
        - cp.packaging_cost_per_order
        - CASE
            WHEN d.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
             AND EXTRACT(HOUR FROM d.created_at_ist) IN (0, 1, 2, 3)
                THEN COALESCE(snc.night_store_cost_per_order, 0.0)
            ELSE 0.0
          END
        - COALESCE(rf.refund_amount, 0.0) AS cm_after_cash_refund
FROM orders_dedup d
CROSS JOIN cost_params cp
INNER JOIN dim_stores st ON d.store_id = st.store_id
INNER JOIN dim_customers c ON d.customer_id = c.customer_id
INNER JOIN dim_riders rd ON d.rider_id = rd.rider_id
INNER JOIN dim_experiment ex ON d.customer_id = ex.customer_id
INNER JOIN dim_rider_cost rc ON EXTRACT(HOUR FROM d.created_at_ist)::INTEGER = rc.order_hour
LEFT JOIN refunds_by_parent rf ON d.order_id = rf.parent_order_id
LEFT JOIN store_night_calendar snc
    ON d.store_id = snc.store_id
   AND CAST(d.created_at_ist AS DATE) = snc.order_date_ist
WHERE d.status = 'DELIVERED'
  AND d.is_test = FALSE;

CREATE OR REPLACE VIEW v_clean_post_launch AS
SELECT *
FROM clean_delivered_orders
WHERE is_post_launch = TRUE;

CREATE OR REPLACE VIEW v_data_quality_summary AS
WITH exact_raw AS (
    SELECT COUNT(*) - COUNT(DISTINCT (
        order_id, customer_id, store_id, rider_id, city_raw,
        created_at_raw, source_system, status, gmv, discount,
        delivery_fee, promo_code, promised_minutes, delivered_minutes, is_test
    )) AS exact_full_row_dups
    FROM raw_orders
),
refund_audit AS (
    SELECT
        COUNT(*) AS total_refunds,
        SUM(CASE WHEN c.is_post_launch = FALSE AND r.refund_created_at_ist >= TIMESTAMP '2026-09-28 00:00:00' THEN 1 ELSE 0 END) AS misattributed_pre_launch,
        SUM(CASE WHEN c.is_night = FALSE AND EXTRACT(HOUR FROM r.refund_created_at_ist) IN (0, 1, 2, 3) THEN 1 ELSE 0 END) AS misattributed_day_to_night_all,
        SUM(CASE WHEN c.is_post_launch = TRUE AND c.is_night = FALSE AND EXTRACT(HOUR FROM r.refund_created_at_ist) IN (0, 1, 2, 3) THEN 1 ELSE 0 END) AS misattributed_day_to_night_post,
        SUM(CASE WHEN c.is_post_launch = TRUE AND c.is_night = TRUE AND EXTRACT(HOUR FROM r.refund_created_at_ist) NOT IN (0, 1, 2, 3) THEN 1 ELSE 0 END) AS misattributed_night_to_day_post,
        SUM(CASE WHEN c.is_night = TRUE AND EXTRACT(HOUR FROM r.refund_created_at_ist) NOT IN (0, 1, 2, 3) THEN 1 ELSE 0 END) AS misattributed_night_to_day
    FROM refunds_linked r
    INNER JOIN clean_delivered_orders c ON r.parent_order_id = c.order_id
)
SELECT
    (SELECT COUNT(*) FROM raw_orders) AS raw_rows,
    (SELECT SUM(CASE WHEN is_utc_raw THEN 1 ELSE 0 END) FROM v_orders_normalized) AS raw_utc_rows,
    (SELECT SUM(CASE WHEN is_non_canonical_city THEN 1 ELSE 0 END) FROM v_orders_normalized) AS raw_non_canonical_city_rows,
    (SELECT SUM(CASE WHEN has_trailing_whitespace THEN 1 ELSE 0 END) FROM v_orders_normalized) AS raw_trailing_whitespace_city_rows,
    (SELECT SUM(CASE WHEN city IS NULL THEN 1 ELSE 0 END) FROM v_orders_normalized) AS unmapped_city_rows,
    (SELECT COUNT(*) FROM v_orders_normalized n JOIN dim_stores s ON n.store_id = s.store_id WHERE n.city <> s.store_city) AS store_city_mismatches,
    (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS duplicate_rows_removed,
    (SELECT exact_full_row_dups FROM exact_raw) AS exact_full_row_dups,
    ((SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup)) - (SELECT exact_full_row_dups FROM exact_raw) AS disguised_dups,
    (SELECT SUM(CASE WHEN is_test THEN 1 ELSE 0 END) FROM raw_orders) AS raw_test_rows,
    (SELECT SUM(CASE WHEN is_test THEN 1 ELSE 0 END) FROM orders_dedup) AS dedup_test_rows,
    (SELECT SUM(CASE WHEN is_test AND status = 'DELIVERED' THEN 1 ELSE 0 END) FROM orders_dedup) AS dedup_test_delivered,
    (SELECT SUM(CASE WHEN is_test AND status = 'CANCELLED' THEN 1 ELSE 0 END) FROM orders_dedup) AS dedup_test_cancelled,
    (SELECT SUM(CASE WHEN is_test AND status = 'REFUNDED' THEN 1 ELSE 0 END) FROM orders_dedup) AS dedup_test_refunded,
    (SELECT SUM(CASE WHEN NOT is_test AND status = 'REFUNDED' THEN 1 ELSE 0 END) FROM raw_orders) AS raw_non_test_refunds,
    (SELECT COUNT(*) FROM refunds_linked) AS dedup_non_test_refunds,
    (SELECT SUM(CASE WHEN NOT is_test AND status = 'CANCELLED' THEN 1 ELSE 0 END) FROM raw_orders) AS raw_non_test_cancelled,
    (SELECT SUM(CASE WHEN status = 'CANCELLED' THEN 1 ELSE 0 END) FROM raw_orders) AS raw_cancelled_all,
    (SELECT SUM(CASE WHEN NOT is_test AND status = 'CANCELLED' THEN 1 ELSE 0 END) FROM orders_dedup) AS dedup_non_test_cancelled,
    (SELECT COUNT(*) FROM clean_delivered_orders) AS clean_delivered_total,
    (SELECT SUM(CASE WHEN NOT is_post_launch THEN 1 ELSE 0 END) FROM clean_delivered_orders) AS clean_delivered_pre,
    (SELECT SUM(CASE WHEN is_post_launch THEN 1 ELSE 0 END) FROM clean_delivered_orders) AS clean_delivered_post,
    (SELECT SUM(CASE WHEN is_post_launch AND NOT is_night THEN 1 ELSE 0 END) FROM clean_delivered_orders) AS clean_delivered_post_day,
    (SELECT SUM(CASE WHEN is_post_launch AND is_night THEN 1 ELSE 0 END) FROM clean_delivered_orders) AS clean_delivered_post_night,
    (SELECT COUNT(*) FROM store_night_calendar) AS total_store_nights,
    (SELECT SUM(CASE WHEN store_night_orders = 0 THEN 1 ELSE 0 END) FROM store_night_calendar) AS zero_order_store_nights,
    (SELECT SUM(store_night_fixed_cost) FROM store_night_calendar) AS total_night_store_fixed_cost,
    (SELECT misattributed_pre_launch FROM refund_audit) AS refund_misattrib_pre_launch,
    (SELECT misattributed_day_to_night_all FROM refund_audit) AS refund_misattrib_day_to_night_all,
    (SELECT misattributed_day_to_night_post FROM refund_audit) AS refund_misattrib_day_to_night_post,
    (SELECT misattributed_night_to_day_post FROM refund_audit) AS refund_misattrib_night_to_day_post,
    (SELECT misattributed_night_to_day FROM refund_audit) AS refund_misattrib_night_to_day;
