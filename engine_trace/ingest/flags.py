import time
import json
from pathlib import Path

import duckdb
import requests

RAW = Path("data/raw")
LICHESS_API = RAW / "lichess_api"
LICHESS_API.mkdir(parents=True, exist_ok=True)
OUT = LICHESS_API / "lichess_users_raw.jsonl"

offset = 0

while True:
    rows = duckdb.sql(
        f"SELECT player FROM 'data/processed/players.parquet' ORDER BY player LIMIT 300 OFFSET {offset}"
        ).fetchall()

    if len(rows) == 0:
        break

    nicks = [row[0] for row in rows]

    body = ",".join(nicks)

    r = requests.post(
        "https://lichess.org/api/users",
        data=body,
        headers={"Content-Type": "text/plain"},
        timeout=30
    )
    if r.status_code == 429:
        print("429 - Waiting 10 minutes")
        time.sleep(600)
        continue
    r.raise_for_status()
    users = r.json()

    with open (OUT, "a", encoding="utf-8" ) as f:
        for u in users:
            f.write(json.dumps(u) + "\n")

    print(f"offset {offset}: saved {len(users)}")
    offset += 300
    time.sleep(2)