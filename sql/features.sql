-- Leakage-safe feature engineering SQL
-- All lookback windows use: WHERE event_time < :txn_event_time
-- This query is parameterized per-transaction for point-in-time correctness.
-- In batch mode, it's executed as a self-join with window functions.

WITH base AS (
    SELECT
        t.txn_id,
        t.user_id,
        t.amount,
        t.card_bin,
        t.device_id,
        t.email,
        t.billing_zip,
        t.shipping_zip,
        t.event_time,
        t.is_fraud,
        EXTRACT(HOUR FROM t.event_time) AS hour_of_day,
        EXTRACT(DOW FROM t.event_time) AS day_of_week
    FROM transactions t
    WHERE t.event_time BETWEEN :start_time AND :end_time
),

-- Velocity features: count of transactions per user/device in various windows
velocity AS (
    SELECT
        b.txn_id,
        -- User velocity
        (SELECT COUNT(*) FROM transactions t2
         WHERE t2.user_id = b.user_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '1 hour') AS user_txn_count_1h,
        (SELECT COUNT(*) FROM transactions t2
         WHERE t2.user_id = b.user_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '24 hours') AS user_txn_count_24h,
        (SELECT COUNT(*) FROM transactions t2
         WHERE t2.user_id = b.user_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '7 days') AS user_txn_count_7d,
        -- Device velocity
        (SELECT COUNT(*) FROM transactions t2
         WHERE t2.device_id = b.device_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '1 hour') AS device_txn_count_1h,
        (SELECT COUNT(*) FROM transactions t2
         WHERE t2.device_id = b.device_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '24 hours') AS device_txn_count_24h,
        (SELECT COUNT(*) FROM transactions t2
         WHERE t2.device_id = b.device_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '7 days') AS device_txn_count_7d
    FROM base b
),

-- User profile features: distinct devices, avg/max amounts
profile AS (
    SELECT
        b.txn_id,
        (SELECT COUNT(DISTINCT t2.device_id) FROM transactions t2
         WHERE t2.user_id = b.user_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '30 days') AS user_distinct_devices_30d,
        (SELECT COALESCE(AVG(t2.amount), 0) FROM transactions t2
         WHERE t2.user_id = b.user_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '30 days') AS user_avg_amount_30d,
        (SELECT COALESCE(MAX(t2.amount), 0) FROM transactions t2
         WHERE t2.user_id = b.user_id
           AND t2.event_time < b.event_time
           AND t2.event_time >= b.event_time - INTERVAL '30 days') AS user_max_amount_30d
    FROM base b
),

-- Mismatch features
mismatch AS (
    SELECT
        b.txn_id,
        CASE WHEN b.billing_zip != b.shipping_zip THEN 1 ELSE 0 END AS zip_mismatch,
        CASE WHEN NOT EXISTS (
            SELECT 1 FROM transactions t2
            WHERE t2.user_id = b.user_id
              AND t2.device_id = b.device_id
              AND t2.event_time < b.event_time
              AND t2.event_time >= b.event_time - INTERVAL '30 days'
        ) THEN 1 ELSE 0 END AS new_device_for_user_30d,
        CASE WHEN NOT EXISTS (
            SELECT 1 FROM transactions t2
            WHERE t2.user_id = b.user_id
              AND SPLIT_PART(t2.email, '@', 2) = SPLIT_PART(b.email, '@', 2)
              AND t2.event_time < b.event_time
              AND t2.event_time >= b.event_time - INTERVAL '90 days'
        ) THEN 1 ELSE 0 END AS new_email_domain_for_user_90d
    FROM base b
),

-- Risk aggregates (leakage-safe: only use labels from before the transaction)
risk_agg AS (
    SELECT
        b.txn_id,
        COALESCE((
            SELECT AVG(CASE WHEN t2.is_fraud THEN 1.0 ELSE 0.0 END)
            FROM transactions t2
            WHERE t2.card_bin = b.card_bin
              AND t2.event_time < b.event_time
              AND t2.event_time >= b.event_time - INTERVAL '30 days'
        ), 0) AS card_bin_fraud_rate_30d,
        COALESCE((
            SELECT AVG(CASE WHEN t2.is_fraud THEN 1.0 ELSE 0.0 END)
            FROM transactions t2
            WHERE SPLIT_PART(t2.email, '@', 2) = SPLIT_PART(b.email, '@', 2)
              AND t2.event_time < b.event_time
              AND t2.event_time >= b.event_time - INTERVAL '30 days'
        ), 0) AS email_domain_risk_30d
    FROM base b
)

SELECT
    b.txn_id,
    b.user_id,
    b.event_time,
    b.is_fraud,
    b.amount,
    b.hour_of_day,
    b.day_of_week,
    v.user_txn_count_1h,
    v.user_txn_count_24h,
    v.user_txn_count_7d,
    v.device_txn_count_1h,
    v.device_txn_count_24h,
    v.device_txn_count_7d,
    p.user_distinct_devices_30d,
    p.user_avg_amount_30d,
    p.user_max_amount_30d,
    CASE WHEN p.user_avg_amount_30d > 0
         THEN b.amount / p.user_avg_amount_30d
         ELSE 0 END AS amount_vs_user_avg,
    m.zip_mismatch,
    m.new_device_for_user_30d,
    m.new_email_domain_for_user_90d,
    r.card_bin_fraud_rate_30d,
    r.email_domain_risk_30d
FROM base b
JOIN velocity v ON b.txn_id = v.txn_id
JOIN profile p ON b.txn_id = p.txn_id
JOIN mismatch m ON b.txn_id = m.txn_id
JOIN risk_agg r ON b.txn_id = r.txn_id
ORDER BY b.event_time;
