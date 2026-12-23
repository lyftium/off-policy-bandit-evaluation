"""SQL analysis: fixture queries in CI; published result schema."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
QUERY_FILES = [
    "01_logger_volume_ctr.sql",
    "02_propensity_inputs.sql",
    "03_position_rates.sql",
    "04_item_support.sql",
    "05_daily_rates.sql",
    "06_chrono_holdout.sql",
    "07_user_feature_rates.sql",
    "08_action_position_support.sql",
]


def _connect_fixture() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript((SQL_DIR / "schema.sql").read_text())
    random_rows = [
        (0, "2019-11-24 00:00:00+00:00", 0, 1, 1, 0.0125, "u0", "a", "b", "c"),
        (1, "2019-11-24 00:01:00+00:00", 1, 2, 0, 0.0125, "u0", "a", "b", "c"),
        (2, "2019-11-25 00:00:00+00:00", 0, 1, 0, 0.0125, "u1", "a", "b", "c"),
        (3, "2019-11-25 00:01:00+00:00", 1, 3, 1, 0.0125, "u1", "a", "b", "c"),
        (4, "2019-11-26 00:00:00+00:00", 0, 2, 0, 0.0125, "u0", "a", "b", "c"),
    ]
    bts_rows = [
        (0, "2019-11-24 00:00:00+00:00", 0, 1, 1, 0.20, "u0", "a", "b", "c"),
        (1, "2019-11-24 00:01:00+00:00", 1, 2, 0, 0.05, "u0", "a", "b", "c"),
        (2, "2019-11-25 00:00:00+00:00", 0, 3, 0, 0.10, "u1", "a", "b", "c"),
    ]
    conn.executemany(
        "INSERT INTO random_all VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        random_rows,
    )
    conn.executemany(
        "INSERT INTO bts_all VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        bts_rows,
    )
    return conn


def test_sql_files_are_select_queries():
    schema = (SQL_DIR / "schema.sql").read_text().lower()
    assert "create table" in schema
    for name in QUERY_FILES:
        text = (SQL_DIR / name).read_text().strip().lower()
        assert text, name
        assert "select" in text
        assert "drop " not in text
        assert "delete " not in text


def test_fixture_logger_counts_and_holdout_split():
    conn = _connect_fixture()
    volume = conn.execute((SQL_DIR / "01_logger_volume_ctr.sql").read_text()).fetchall()
    by_log = {row[0]: row for row in volume}
    assert by_log["random/all"][1] == 5
    assert by_log["random/all"][2] == 2
    assert by_log["bts/all"][1] == 3
    assert by_log["bts/all"][2] == 1

    propensity = conn.execute((SQL_DIR / "02_propensity_inputs.sql").read_text()).fetchall()
    random_p = next(row for row in propensity if row[0] == "random/all")
    assert random_p[2] == 1
    assert random_p[6] == 5
    assert random_p[7] == 0

    holdout = conn.execute((SQL_DIR / "06_chrono_holdout.sql").read_text()).fetchall()
    splits = {row[0]: row for row in holdout}
    # int(5 * 0.7) == 3
    assert splits["train_first_70pct"][1] == 3
    assert splits["holdout_last_30pct"][1] == 2
    conn.close()


def test_published_sql_results_schema():
    path = SQL_DIR / "results.json"
    data = json.loads(path.read_text())
    for key in ("engine", "sqlite_version", "command", "dataset", "loaded_rows", "queries"):
        assert key in data, f"missing {key}"
    assert data["engine"] == "sqlite"
    assert "run_sql_analysis.py" in data["command"]
    dataset = data["dataset"]
    assert dataset["name"] == "Open Bandit Dataset"
    assert dataset["campaign"] == "all"
    assert "zip" in dataset
    assert dataset["zip"]["bytes"] == 412931917
    queries = data["queries"]
    for name in QUERY_FILES:
        assert name in queries, f"missing query {name}"
        assert isinstance(queries[name], list) and len(queries[name]) >= 1


def test_sql_logged_rates_match_published_campaign_inputs():
    sql = json.loads((SQL_DIR / "results.json").read_text())
    published = json.loads((ROOT / "results.json").read_text())
    by_log = {row["log_name"]: row for row in sql["queries"]["01_logger_volume_ctr.sql"]}
    assert by_log["random/all"]["rounds"] == published["n_random_rounds"]
    assert by_log["random/all"]["ctr"] == published["random_ctr"]
    assert by_log["bts/all"]["rounds"] == published["e1_bts_rounds"]
    assert by_log["bts/all"]["ctr"] == published["e1_ground_truth_ctr"]
    holdout = next(
        row
        for row in sql["queries"]["06_chrono_holdout.sql"]
        if row["split"] == "holdout_last_30pct"
    )
    assert holdout["rounds"] == published["e2_test_rounds"]
    assert holdout["ctr"] == published["e2_test_on_policy_ctr"]
