from pathlib import Path

import duckdb
from huggingface_hub import hf_hub_download, list_repo_files

RAW = Path("data/raw")
TMP = RAW / "tmp"
PARTS = RAW / "parts"
TMP.mkdir(parents=True, exist_ok=True)
PARTS.mkdir(parents=True, exist_ok=True)

REPO = "Lichess/standard-chess-games"
N_FILES = 4

files = list_repo_files(REPO, repo_type="dataset")
months = sorted({
    f.split("/")[1] + "/" + f.split("/")[2]
    for f in files
    if f.startswith("data/year=")
})
latest = months[-1]
print("Najnowszy miesiąc:", latest)

month_files = sorted(f for f in files if f.startswith(f"data/{latest}/"))
tail = month_files[-N_FILES:]

for i, remote in enumerate(tail, start=1):
    part = PARTS / Path(remote).name
    if part.exists():
        print(f"[{i}/{len(tail)}] pomijam, już przetworzony: {part.name}")
        continue

    print(f"[{i}/{len(tail)}] pobieram {remote}")
    local = Path(hf_hub_download(REPO, remote, repo_type="dataset", local_dir=TMP))

    duckdb.sql(f"""
        COPY (
            SELECT White, Black, WhiteElo, BlackElo, TimeControl,
                   Result, UTCDate, Site, movetext
            FROM '{local.as_posix()}'
            WHERE Event LIKE 'Rated Blitz%'
        ) TO '{part.as_posix()}' (FORMAT PARQUET)
    """)

    local.unlink()

print(duckdb.sql(f"""
    SELECT COUNT(*) AS games, MIN(UTCDate) AS first_day, MAX(UTCDate) AS last_day
    FROM '{PARTS.as_posix()}/*.parquet'
"""))