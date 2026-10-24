import duckdb
import requests

rows = duckdb.sql(
    "SELECT player FROM 'data/processed/players.parquet' LIMIT 300;"
).fetchall()
print(rows[:3])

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
print(users)