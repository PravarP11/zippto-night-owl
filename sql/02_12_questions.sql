-- Zippto Night Owl: Standalone Verified DuckDB SQL Queries for Q1-Q12
-- Prerequisite: execute sql/01_clean_pipeline.sql in the same DuckDB session.

-- [Q1] How many delivered orders are there after cleaning (all 16 weeks)?
SELECT
    COUNT(*) AS delivered_orders_all_16_weeks
FROM clean_delivered_orders;

-- [Q2] What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.
SELECT
    ROW_NUMBER() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank,
    city,
    ROUND(SUM(net_gmv), 2) AS net_gmv_inr,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv_inr
FROM v_clean_post_launch
GROUP BY city
ORDER BY net_gmv_inr DESC;

-- [Q3] What share of orders since launch are night orders (%)?
SELECT
    COUNT(*) AS post_launch_orders,
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 4) AS night_share_pct
FROM v_clean_post_launch;

-- [Q4] What is the average order value (GMV) of night and day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_inr
FROM v_clean_post_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- [Q5] What is the on-time % (delivered_minutes <= promised_minutes) for night and day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    SUM(CASE WHEN is_on_time THEN 1 ELSE 0 END) AS on_time_orders,
    COUNT(*) AS total_orders,
    ROUND(100.0 * SUM(CASE WHEN is_on_time THEN 1 ELSE 0 END) / COUNT(*), 4) AS on_time_pct,
    ROUND(AVG(promised_minutes), 1) AS avg_promised_minutes,
    ROUND(AVG(delivered_minutes), 2) AS avg_delivered_minutes
FROM v_clean_post_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- [Q6] What is the contribution margin per order for night and day orders since launch?
-- Includes store-night fixed cost spread across store-night orders plus zero-order store-night cost.
WITH zero_order_cost AS (
    SELECT COALESCE(SUM(store_night_fixed_cost), 0.0) AS unallocated_cost
    FROM store_night_calendar
    WHERE store_night_orders = 0
)
SELECT
    CASE WHEN p.is_night THEN 'Night' ELSE 'Day' END AS daypart,
    COUNT(*) AS orders,
    ROUND((SUM(p.full_cm) - CASE WHEN p.is_night THEN MAX(z.unallocated_cost) ELSE 0.0 END) / COUNT(*), 4) AS cm_per_order_inr,
    ROUND(SUM(p.full_cm) - CASE WHEN p.is_night THEN MAX(z.unallocated_cost) ELSE 0.0 END, 2) AS total_cm_inr,
    ROUND((SUM(p.cm_after_cash_refund) - CASE WHEN p.is_night THEN MAX(z.unallocated_cost) ELSE 0.0 END) / COUNT(*), 4) AS cm_after_cash_refund_per_order_inr
FROM v_clean_post_launch p
CROSS JOIN zero_order_cost z
GROUP BY p.is_night
ORDER BY p.is_night DESC;

-- [Q7] Which city has the most negative contribution margin per night order?
SELECT
    ROW_NUMBER() OVER (ORDER BY SUM(full_cm) / COUNT(*) ASC) AS worst_rank,
    city,
    COUNT(*) AS night_orders,
    ROUND(SUM(full_cm) / COUNT(*), 4) AS night_cm_per_order_inr,
    ROUND(SUM(full_cm), 2) AS total_night_cm_inr
FROM v_clean_post_launch
WHERE is_night = TRUE
GROUP BY city
ORDER BY night_cm_per_order_inr ASC;

-- [Q8] Night repeat rate: of customers with >=1 night order since launch, what % placed >=2?
WITH night_buyers AS (
    SELECT
        customer_id,
        COUNT(*) AS night_orders
    FROM v_clean_post_launch
    WHERE is_night = TRUE
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_buyers,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_night_buyers,
    ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 4) AS night_repeat_rate_pct
FROM night_buyers;

-- [Q9] Refund rate (refunded GMV as % of GMV) for night and day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS daypart,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv_inr,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 4) AS refund_rate_pct
FROM v_clean_post_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- [Q10] How many duplicate order rows did you remove?
SELECT
    (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS duplicate_rows_removed;

-- [Q11] How many raw rows have timestamps stamped in UTC?
SELECT
    SUM(CASE WHEN ENDS_WITH(created_at_raw, 'Z') THEN 1 ELSE 0 END) AS raw_utc_rows
FROM raw_orders;

-- [Q12] Experiment: night orders per assigned user (free_delivery vs control) and % lift?
WITH user_night AS (
    SELECT
        ex.customer_id,
        ex.experiment_group,
        COALESCE(n.night_orders, 0) AS night_orders
    FROM dim_experiment ex
    LEFT JOIN (
        SELECT customer_id, COUNT(*) AS night_orders
        FROM v_clean_post_launch
        WHERE is_night = TRUE
        GROUP BY customer_id
    ) n ON ex.customer_id = n.customer_id
),
grp AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_users,
        SUM(night_orders) AS total_night_orders,
        SUM(night_orders)::DOUBLE / COUNT(*) AS orders_per_assigned_user
    FROM user_night
    GROUP BY experiment_group
)
SELECT
    f.assigned_users AS free_delivery_users,
    f.total_night_orders AS free_delivery_orders,
    ROUND(f.orders_per_assigned_user, 6) AS free_delivery_rate,
    c.assigned_users AS control_users,
    c.total_night_orders AS control_orders,
    ROUND(c.orders_per_assigned_user, 6) AS control_rate,
    ROUND(f.orders_per_assigned_user - c.orders_per_assigned_user, 6) AS abs_diff,
    ROUND(100.0 * (f.orders_per_assigned_user - c.orders_per_assigned_user) / c.orders_per_assigned_user, 4) AS pct_lift
FROM grp f
CROSS JOIN grp c
WHERE f.experiment_group = 'free_delivery'
  AND c.experiment_group = 'control';
