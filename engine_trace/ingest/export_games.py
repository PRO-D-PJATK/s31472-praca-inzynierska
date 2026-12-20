"""All games of the accounts from paths.accounts, with moves and clock.

python -m engine_trace.ingest.export_games --config config/pilot.yaml

Only reads data/raw/parts. Game filters are applied later, in the analysis stage.
"""

import argparse
import sys
import time
from pathlib import Path

import duckdb

from engine_trace.config import load

REQUIRED = ["Site", "White", "Black", "Result", "movetext"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def export_games(cfg):
    p = cfg["paths"]
    files = sorted(Path(p["parts"]).rglob("*.parquet"))
    if not files:
        sys.exit(f"No .parquet files in {Path(p['parts']).resolve()}")
    if not Path(p["accounts"]).exists():
        sys.exit(f"No file {p['accounts']}. Run python -m engine_trace.ingest.labels first.")

    con = duckdb.connect()
    con.execute(f"set memory_limit='{cfg['duckdb']['memory_limit']}'")
    lst = ", ".join(f"'{f.as_posix()}'" for f in files)
    con.execute(f"create view src as select * from read_parquet([{lst}], union_by_name=true)")
    have = [c for (c,) in con.execute("select column_name from (describe src)").fetchall()]
    miss = [c for c in REQUIRED if c not in have]
    if miss:
        sys.exit(f"Missing columns {miss}. Found: {have}")

    acc = Path(p["accounts"]).as_posix()
    con.execute(f"create table acc as select lower(id) as id from read_csv('{acc}')")
    log(f"{len(files)} parquet files, {con.execute('select count(*) from acc').fetchone()[0]} accounts")

    out = Path(p["games"])
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        copy (select * from src
              where lower("White") in (select id from acc)
                 or lower("Black") in (select id from acc))
        to '{out.as_posix()}' (format parquet, compression zstd)
    """)
    n = con.execute(f"select count(*) from read_parquet('{out.as_posix()}')").fetchone()[0]
    log(f"{n} games, {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    export_games(load(args.config))


if __name__ == "__main__":
    main()
