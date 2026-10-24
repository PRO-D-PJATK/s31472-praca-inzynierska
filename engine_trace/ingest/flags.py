import time

import duckdb
import requests

offset = 0

while True:
    rows = duckdb.sql(
        f"SELECT player FROM 'data/processed/players.parquet' ORDER BY player LIMIT 300 OFFSET {offset}"
        ).fetchall()
    print(rows[:3])

    if len(rows) == 0:
        break

    nicks = [row[0] for row in rows]
    print(nicks[:3])

    body = ",".join(nicks)
    print(body[:50])

    r = requests.post(
        "https://lichess.org/api/users",
        data=body,
        headers={"Content-Type": "text/plain"},
        timeout=30
    )
    users = r.json()
    print(len(nicks))
    print(len(users))

    for u in users:
        print(u["id"])
        print(u.get("tosViolation", False))

    offset += 300
    time.sleep(1)