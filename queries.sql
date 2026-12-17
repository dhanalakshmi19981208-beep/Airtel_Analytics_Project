
-- ============================================================
-- PART B: NINE SQL QUERIES
-- Database: data/care.db
-- SQL Engine: SQLite
-- ============================================================


-- ============================================================
-- Q01: FILTER SUBSCRIBERS
-- Delhi or Pune
-- Monthly charges between 600 and 900
-- Name starts with A
-- Highest charges first
-- Return rows 6 to 15
-- ============================================================

-- name: q01_filter

SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY
    monthly_charges_inr DESC,
    subscriber_id ASC
LIMIT 10 OFFSET 5;


-- ============================================================
-- Q02: PLAN SUMMARY
-- Number of subscribers per plan
-- Average monthly charges
-- Churn rate percentage
-- ============================================================

-- name: q02_plan_summary

SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(
        SUM(s.churned) * 100.0 /
        COUNT(s.subscriber_id),
        2
    ) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id
ORDER BY
    p.plan_id;


-- ============================================================
-- Q03: PLAN LEFT JOIN
-- Include all plans, even if nobody uses the plan
-- ============================================================

-- name: q03_plan_leftjoin

SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY
    p.plan_id,
    p.plan_name
ORDER BY
    p.plan_id;


-- ============================================================
-- Q04: IDLE AGENTS
-- Agents who have not handled any tickets
-- ============================================================

-- name: q04_idle_agents

SELECT
    a.agent_id,
    a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t
    ON a.agent_id = t.agent_id
WHERE
    t.ticket_id IS NULL
ORDER BY
    a.agent_id;


-- ============================================================
-- Q05: SET OPERATIONS
-- Billing subscribers and router subscribers
-- UNION ALL, UNION, INTERSECT, EXCEPT
-- ============================================================

-- name: q05_set_operations

WITH
billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE LOWER(category) = 'billing'
),

router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE LOWER(category) = 'router'
),

union_all_result AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),

union_result AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),

intersect_result AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),

billing_only_result AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)

SELECT
    (SELECT COUNT(*) FROM union_all_result)
        AS n_union_all,

    (SELECT COUNT(*) FROM union_result)
        AS n_union,

    (SELECT COUNT(*) FROM intersect_result)
        AS n_intersect,

    (SELECT COUNT(*) FROM billing_only_result)
        AS n_billing_only;


-- ============================================================
-- Q06: SLOW BILLING SUBSCRIBERS
-- Five subscribers whose average closed billing ticket
-- resolution time is above the overall billing average
-- ============================================================

-- name: q06_slow_billing_subscribers

WITH subscriber_billing AS (

    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE LOWER(category) = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id

),

overall_billing AS (

    SELECT
        AVG(resolution_hours) AS overall_avg_hours
    FROM tickets
    WHERE LOWER(category) = 'billing'
      AND resolution_hours IS NOT NULL

)

SELECT
    sb.subscriber_id,
    sb.n_tickets,
    sb.avg_hours
FROM subscriber_billing AS sb
WHERE sb.avg_hours > (
    SELECT overall_avg_hours
    FROM overall_billing
)
ORDER BY
    sb.avg_hours DESC,
    sb.subscriber_id ASC
LIMIT 5;


-- ============================================================
-- Q07: TOP THREE SUBSCRIBERS PER CITY
-- ROW_NUMBER, RANK, DENSE_RANK
-- Average charges per city
-- ============================================================

-- name: q07_top_per_city

WITH ranked_subscribers AS (

    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY
                monthly_charges_inr DESC,
                subscriber_id ASC
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr

    FROM subscribers

)

SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    ROUND(city_avg_charges_inr, 2)
        AS city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY
    city ASC,
    row_num ASC;


-- ============================================================
-- Q08: MONTHLY USAGE TREND
-- October usage
-- September usage
-- Percentage change
-- Three-month moving average
-- ============================================================

-- name: q08_usage_trend

WITH usage_windows AS (

    SELECT
        subscriber_id,
        month,
        data_gb,

        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_gb,

        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_avg_gb

    FROM monthly_usage

)

SELECT
    subscriber_id,

    ROUND(data_gb, 2)
        AS usage_oct_gb,

    ROUND(previous_month_gb, 2)
        AS usage_sep_gb,

    ROUND(
        (data_gb - previous_month_gb) * 100.0 /
        NULLIF(previous_month_gb, 0),
        2
    ) AS usage_change_pct,

    ROUND(moving_avg_gb, 2)
        AS usage_3m_avg_gb

FROM usage_windows
WHERE month = (
    SELECT MAX(month)
    FROM monthly_usage
)
ORDER BY
    subscriber_id ASC;


-- ============================================================
-- Q09: SUBSCRIBER FEATURE TABLE
-- This output is used in Part D churn modelling
-- Three CTEs
-- One INNER JOIN
-- Two LEFT JOINs
-- ============================================================

-- name: q09_features

WITH usage_features AS (

    SELECT
        subscriber_id,
        data_gb AS usage_oct_gb,
        previous_month_gb,
        moving_avg_gb
    FROM (

        SELECT
            subscriber_id,
            month,
            data_gb,

            LAG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
            ) AS previous_month_gb,

            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS moving_avg_gb

        FROM monthly_usage

    )
    WHERE month = (
        SELECT MAX(month)
        FROM monthly_usage
    )

),


ticket_features AS (

    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,

        AVG(resolution_hours) AS avg_resolution_hours

    FROM tickets
    WHERE date(created_at) >= date('2026-10-31', '-90 days')
      AND date(created_at) <= date('2026-10-31')
    GROUP BY subscriber_id

),

high_priority_features AS (

    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets

    FROM tickets
    WHERE LOWER(priority) = 'high'
      AND date(created_at) >= date('2026-10-31', '-90 days')
      AND date(created_at) <= date('2026-10-31')
    GROUP BY subscriber_id

)

SELECT

    s.subscriber_id,

    p.line,

    s.contract,

    s.tenure_months,

    s.monthly_charges_inr,

    s.support_calls_30d,

    s.autopay,

    tf.tickets_90d,

    ROUND(tf.avg_resolution_hours, 2)
        AS avg_resolution_hours,

    hp.high_priority_tickets,

    ROUND(
        (uf.usage_oct_gb - uf.previous_month_gb)
        * 100.0 /
        NULLIF(uf.previous_month_gb, 0),
        2
    ) AS usage_change_pct,

    ROUND(uf.moving_avg_gb, 2)
        AS usage_3m_avg_gb,

    s.cancellation_reason,

    s.retention_offer_declined,

    s.churned

FROM subscribers AS s

INNER JOIN plans AS p
    ON s.plan_id = p.plan_id

LEFT JOIN ticket_features AS tf
    ON s.subscriber_id = tf.subscriber_id

LEFT JOIN high_priority_features AS hp
    ON s.subscriber_id = hp.subscriber_id

LEFT JOIN usage_features AS uf
    ON s.subscriber_id = uf.subscriber_id

ORDER BY
    s.subscriber_id ASC;
