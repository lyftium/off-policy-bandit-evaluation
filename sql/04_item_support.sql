-- Q4. How even is item exposure, and how wide is the item CTR range?
WITH random_item AS (
    SELECT item_id, COUNT(*) AS rounds, AVG(click) AS ctr
    FROM random_all
    GROUP BY item_id
),
bts_item AS (
    SELECT item_id, COUNT(*) AS rounds, AVG(click) AS ctr
    FROM bts_all
    GROUP BY item_id
),
random_ranked AS (
    SELECT
        ctr,
        ROW_NUMBER() OVER (ORDER BY ctr, item_id) AS rn,
        COUNT(*) OVER () AS n_items
    FROM random_item
),
bts_ranked AS (
    SELECT
        ctr,
        ROW_NUMBER() OVER (ORDER BY ctr, item_id) AS rn,
        COUNT(*) OVER () AS n_items
    FROM bts_item
)
SELECT
    'random/all' AS log_name,
    (SELECT COUNT(*) FROM random_item) AS n_items,
    (SELECT MIN(rounds) FROM random_item) AS min_item_rounds,
    (SELECT MAX(rounds) FROM random_item) AS max_item_rounds,
    (SELECT MIN(ctr) FROM random_item) AS item_ctr_min,
    (
        SELECT AVG(ctr)
        FROM random_ranked
        WHERE rn IN ((n_items + 1) / 2, (n_items + 2) / 2)
    ) AS item_ctr_median,
    (SELECT MAX(ctr) FROM random_item) AS item_ctr_max
UNION ALL
SELECT
    'bts/all' AS log_name,
    (SELECT COUNT(*) FROM bts_item) AS n_items,
    (SELECT MIN(rounds) FROM bts_item) AS min_item_rounds,
    (SELECT MAX(rounds) FROM bts_item) AS max_item_rounds,
    (SELECT MIN(ctr) FROM bts_item) AS item_ctr_min,
    (
        SELECT AVG(ctr)
        FROM bts_ranked
        WHERE rn IN ((n_items + 1) / 2, (n_items + 2) / 2)
    ) AS item_ctr_median,
    (SELECT MAX(ctr) FROM bts_item) AS item_ctr_max;
