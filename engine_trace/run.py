"""Whole pipeline for one config, from the raw data to the results table.

python -m engine_trace.run --config config/pilot.yaml [--allow-dirty]

Steps that already have their output are skipped: labels, account list, games export, engine analysis.
Stage 1 (download.py, players.py, flags.py) is run separately, once.
"""

import argparse
from pathlib import Path

from engine_trace import runlog
from engine_trace.analysis import run as analysis
from engine_trace.config import load
from engine_trace.ingest.export_games import export_games
from engine_trace.ingest.labels import build_labels, build_sample
from engine_trace.modeling import run as modeling


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    p = cfg["paths"]
    out = runlog.start(cfg, args.allow_dirty)
    log = runlog.Log(out / "log.txt")

    if not Path(p["labels"]).exists():
        build_labels(cfg)
    if not Path(p["accounts"]).exists():
        build_sample(cfg)
    if not Path(p["games"]).exists():
        export_games(cfg)
    analysis.run(cfg, log)
    modeling.run(cfg, out, log)


if __name__ == "__main__":
    main()
