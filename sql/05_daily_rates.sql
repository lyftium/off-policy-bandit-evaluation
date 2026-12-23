-- Q5. Are daily volume and CTR stable across the logged week?
SELECT
    'random/all' AS log_name,
    substr(timestamp, 1, 10) AS calendar_day,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr
FROM random_all
GROUP BY calendar_day
UNION ALL
SELECT
    'bts/all' AS log_name,
    substr(timestamp, 1, 10) AS calendar_day,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr
FROM bts_all
GROUP BY calendar_day
ORDER BY log_name, calendar_day;
