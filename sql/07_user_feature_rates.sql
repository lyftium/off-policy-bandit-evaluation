-- Q7. Does observed CTR vary across hashed user_feature_0 levels on the uniform log?
SELECT
    user_feature_0,
    COUNT(*) AS rounds,
    SUM(click) AS clicks,
    AVG(click) AS ctr
FROM random_all
GROUP BY user_feature_0
ORDER BY rounds DESC, user_feature_0;
