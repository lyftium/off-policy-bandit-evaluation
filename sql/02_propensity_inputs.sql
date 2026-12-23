-- Q2. What logging propensities would an IPW estimator consume?
-- Uniform random logging on 80 items implies propensity 1/80 = 0.0125.
SELECT
    'random/all' AS log_name,
    COUNT(*) AS rounds,
    COUNT(DISTINCT propensity_score) AS distinct_propensities,
    MIN(propensity_score) AS min_propensity,
    AVG(propensity_score) AS mean_propensity,
    MAX(propensity_score) AS max_propensity,
    SUM(CASE WHEN propensity_score = 0.0125 THEN 1 ELSE 0 END) AS rounds_at_one_over_80,
    SUM(CASE WHEN propensity_score <= 0 THEN 1 ELSE 0 END) AS nonpositive_propensities
FROM random_all
UNION ALL
SELECT
    'bts/all' AS log_name,
    COUNT(*) AS rounds,
    COUNT(DISTINCT propensity_score) AS distinct_propensities,
    MIN(propensity_score) AS min_propensity,
    AVG(propensity_score) AS mean_propensity,
    MAX(propensity_score) AS max_propensity,
    SUM(CASE WHEN propensity_score = 0.0125 THEN 1 ELSE 0 END) AS rounds_at_one_over_80,
    SUM(CASE WHEN propensity_score <= 0 THEN 1 ELSE 0 END) AS nonpositive_propensities
FROM bts_all;
