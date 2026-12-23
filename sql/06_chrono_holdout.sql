-- Q6. What counts and rates does a chronological 70/30 split produce?
-- Cut index is CAST(n * 0.7 AS INTEGER), matching int(n * 0.7) in the Python driver.
-- Ties on timestamp keep publisher CSV order via src_row.
WITH ordered AS (
    SELECT
        click,
        ROW_NUMBER() OVER (ORDER BY timestamp, src_row) AS rn,
        COUNT(*) OVER () AS n
    FROM random_all
)
SELECT
    CASE
        WHEN rn <= CAST(n * 0.7 AS INTEGER) THEN 'train_first_70pct'
        ELSE 'holdout_last_30pct'
    END AS split,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr,
    MIN(rn) AS first_rank,
    MAX(rn) AS last_rank
FROM ordered
GROUP BY split
ORDER BY first_rank;
