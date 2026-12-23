-- Q8. How many slot-item actions appear, and how thin is the rarest cell?
-- Overlap for off-policy evaluation depends on these logged cells.
WITH random_cell AS (
    SELECT position, item_id, COUNT(*) AS rounds, SUM(click) AS clicks
    FROM random_all
    GROUP BY position, item_id
),
bts_cell AS (
    SELECT position, item_id, COUNT(*) AS rounds, SUM(click) AS clicks
    FROM bts_all
    GROUP BY position, item_id
)
SELECT
    'random/all' AS log_name,
    COUNT(*) AS observed_slot_item_cells,
    MIN(rounds) AS min_cell_rounds,
    MAX(rounds) AS max_cell_rounds,
    SUM(CASE WHEN clicks = 0 THEN 1 ELSE 0 END) AS cells_with_zero_clicks
FROM random_cell
UNION ALL
SELECT
    'bts/all' AS log_name,
    COUNT(*) AS observed_slot_item_cells,
    MIN(rounds) AS min_cell_rounds,
    MAX(rounds) AS max_cell_rounds,
    SUM(CASE WHEN clicks = 0 THEN 1 ELSE 0 END) AS cells_with_zero_clicks
FROM bts_cell;
