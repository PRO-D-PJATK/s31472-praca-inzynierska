"""Labels from the Lichess API answers and the list of accounts for one experiment.

python -m engine_trace.ingest.labels --config config/pilot.yaml

Writes data/labels/labels.csv (id, label, fetched) and the account list from paths.accounts (id, grp).
Files that already exist are kept (they are in git), --force builds them again.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

from engine_trace.config import load


def build_labels(cfg):
    src = Path(cfg["paths"]["flags"])
    if not src.exists():
        sys.exit(f"No file {src}. Run python -m engine_trace.ingest.flags first.")
    # fetched = date of the last write to the file
    fetched = dt.date.fromtimestamp(src.stat().st_mtime).isoformat()
    rows = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            u = json.loads(line)
            if u.get("disabled"):
                label = "closed"
            elif u.get("tosViolation"):
                label = "flagged"
            else:
                label = "clean"
            rows.append((u["id"].lower(), label))
    lab = pd.DataFrame(rows, columns=["id", "label"]).drop_duplicates("id")
    lab["fetched"] = fetched
    out = Path(cfg["paths"]["labels"])
    out.parent.mkdir(parents=True, exist_ok=True)
    lab.to_csv(out, index=False)
    print(f"{out}: {len(lab)} accounts {lab['label'].value_counts().to_dict()}, fetched {fetched}")
    return lab


def build_sample(cfg):
    p, s = cfg["paths"], cfg["sample"]
    lab = pd.read_csv(p["labels"])
    players = pd.read_parquet(p["players"])
    players["id"] = players["player"].str.lower()
    d = lab[lab["label"] != "closed"].merge(players[["id", "games"]], on="id")
    d = d[d["games"] >= s["min_games"]]
    if s.get("max_games"):
        d = d[d["games"] <= s["max_games"]]
    for f in s.get("exclude") or []:
        if Path(f).exists():
            d = d[~d["id"].isin(pd.read_csv(f)["id"].str.lower())]
    d = d.sort_values("id")
    fl, cl = d[d["label"] == "flagged"], d[d["label"] == "clean"]
    if s.get("n_clean"):
        cl = cl.sample(s["n_clean"], random_state=s["seed"])
    out = pd.concat([fl, cl]).rename(columns={"label": "grp"})[["id", "grp"]]
    out = out.sort_values(["grp", "id"]).reset_index(drop=True)
    Path(p["accounts"]).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p["accounts"], index=False)
    print(f"{p['accounts']}: {out['grp'].value_counts().to_dict()}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    for path, build in ((cfg["paths"]["labels"], build_labels), (cfg["paths"]["accounts"], build_sample)):
        if Path(path).exists() and not args.force:
            print(f"{path} exists, kept (--force builds it again)")
        else:
            build(cfg)


if __name__ == "__main__":
    main()
