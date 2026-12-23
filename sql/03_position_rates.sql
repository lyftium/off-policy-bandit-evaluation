-- Q3. Do volume and click rate differ by recommendation slot?
SELECT
    'random/all' AS log_name,
    position,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr
FROM random_all
GROUP BY position
UNION ALL
SELECT
    'bts/all' AS log_name,
    position,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr
FROM bts_all
GROUP BY position
ORDER BY log_name, position;
