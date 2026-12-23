-- Analysis tables for Open Bandit Dataset campaign `all`.
-- Affinity columns stay in the publisher CSVs; these queries use logging fields only.

CREATE TABLE IF NOT EXISTS random_all (
    src_row INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL,
    item_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    click INTEGER NOT NULL,
    propensity_score REAL NOT NULL,
    user_feature_0 TEXT NOT NULL,
    user_feature_1 TEXT NOT NULL,
    user_feature_2 TEXT NOT NULL,
    user_feature_3 TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bts_all (
    src_row INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL,
    item_id INTEGER NOT NULL,
    position INTEGER NOT NULL,
    click INTEGER NOT NULL,
    propensity_score REAL NOT NULL,
    user_feature_0 TEXT NOT NULL,
    user_feature_1 TEXT NOT NULL,
    user_feature_2 TEXT NOT NULL,
    user_feature_3 TEXT NOT NULL
);
