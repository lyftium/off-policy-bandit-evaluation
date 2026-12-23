-- Q1. How many rounds and clicks did each logger record, and what is observed CTR?
SELECT
    'random/all' AS log_name,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr,
    MIN(timestamp) AS first_timestamp,
    MAX(timestamp) AS last_timestamp,
    COUNT(DISTINCT substr(timestamp, 1, 10)) AS calendar_days
FROM random_all
UNION ALL
SELECT
    'bts/all' AS log_name,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr,
    MIN(timestamp) AS first_timestamp,
    MAX(timestamp) AS last_timestamp,
    COUNT(DISTINCT substr(timestamp, 1, 10)) AS calendar_days
FROM bts_all;
