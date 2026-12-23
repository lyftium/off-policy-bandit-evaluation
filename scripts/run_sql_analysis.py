"""Load Open Bandit `all` logs into SQLite and run the published SQL.

    python scripts/run_sql_analysis.py --data data/open_bandit_dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
USECOLS = [
    "timestamp",
    "item_id",
    "position",
    "click",
    "propensity_score",
    "user_feature_0",
    "user_feature_1",
    "user_feature_2",
    "user_feature_3",
]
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
INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_random_ts ON random_all (timestamp, src_row)",
    "CREATE INDEX IF NOT EXISTS idx_random_pos ON random_all (position)",
    "CREATE INDEX IF NOT EXISTS idx_random_item ON random_all (item_id)",
    "CREATE INDEX IF NOT EXISTS idx_bts_ts ON bts_all (timestamp, src_row)",
    "CREATE INDEX IF NOT EXISTS idx_bts_pos ON bts_all (position)",
    "CREATE INDEX IF NOT EXISTS idx_bts_item ON bts_all (item_id)",
]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def load_log(conn: sqlite3.Connection, csv_path: Path, table: str, chunksize: int) -> int:
    conn.execute(f"DELETE FROM {table}")
    inserted = 0
    reader = pd.read_csv(csv_path, usecols=USECOLS, chunksize=chunksize)
    for chunk in reader:
        frame = chunk.loc[:, USECOLS].copy()
        frame.insert(0, "src_row", range(inserted, inserted + len(frame)))
        frame.to_sql(table, conn, if_exists="append", index=False)
        inserted += len(frame)
        print(f"{table}: {inserted} rows", flush=True)
    return inserted


def rows_as_dicts(cursor: sqlite3.Cursor) -> list[dict]:
    columns = [col[0] for col in cursor.description]
    out = []
    for row in cursor.fetchall():
        item = {}
        for key, value in zip(columns, row):
            if isinstance(value, float):
                item[key] = float(value)
            else:
                item[key] = value
        out.append(item)
    return out


def run_queries(conn: sqlite3.Connection) -> dict:
    results = {}
    for name in QUERY_FILES:
        sql = (SQL_DIR / name).read_text()
        cursor = conn.execute(sql)
        results[name] = rows_as_dicts(cursor)
        print(name, json.dumps(results[name]), flush=True)
    return results


def dataset_block(data_root: Path, zip_path: Path | None) -> dict:
    version_path = data_root / "VERSION"
    block = {
        "name": "Open Bandit Dataset",
        "campaign": "all",
        "logs": ["random/all/all.csv", "bts/all/all.csv"],
        "license": "CC BY 4.0",
        "source_url": "https://research.zozo.com/data_release/open_bandit_dataset.zip",
        "version_file": version_path.read_text().strip() if version_path.exists() else None,
        "files": {
            "random/all/all.csv": file_identity(data_root / "random/all/all.csv"),
            "bts/all/all.csv": file_identity(data_root / "bts/all/all.csv"),
        },
    }
    if zip_path is not None and zip_path.exists():
        block["zip"] = file_identity(zip_path)
    return block


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/open_bandit_dataset")
    parser.add_argument("--zip", default="data/open_bandit_dataset.zip")
    parser.add_argument("--db", default="data/obd_sql.sqlite")
    parser.add_argument("--out", default="sql/results.json")
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--skip-load", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data)
    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = OFF")
    conn.executescript((SQL_DIR / "schema.sql").read_text())

    loaded = {}
    if not args.skip_load:
        loaded["random_all"] = load_log(
            conn, data_root / "random/all/all.csv", "random_all", args.chunksize
        )
        loaded["bts_all"] = load_log(
            conn, data_root / "bts/all/all.csv", "bts_all", args.chunksize
        )
        conn.commit()
        for statement in INDEX_SQL:
            conn.execute(statement)
        conn.commit()
    else:
        loaded["random_all"] = conn.execute("SELECT COUNT(*) FROM random_all").fetchone()[0]
        loaded["bts_all"] = conn.execute("SELECT COUNT(*) FROM bts_all").fetchone()[0]

    queries = run_queries(conn)
    conn.close()

    zip_path = Path(args.zip) if args.zip else None
    payload = {
        "engine": "sqlite",
        "sqlite_version": sqlite3.sqlite_version,
        "command": (
            "python scripts/run_sql_analysis.py "
            f"--data {args.data} --zip {args.zip} --db {args.db} --out {args.out}"
        ),
        "dataset": dataset_block(data_root, zip_path),
        "loaded_rows": loaded,
        "queries": queries,
        "runtime_sec": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", out_path, "runtime_sec", payload["runtime_sec"], flush=True)


if __name__ == "__main__":
    main()
