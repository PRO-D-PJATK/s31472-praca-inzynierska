"""Stages 2-3: Stockfish analysis, move table and account tables.

python -m engine_trace.analysis.run --config config/pilot.yaml

Writes to paths.processed: moves_d<depth>/part_*.parquet, games.parquet and accounts_n<N>.parquet.
If the move table for the selected games already exists, the engine is not started again.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from engine_trace.analysis.engine import run_engine, select_games
from engine_trace.analysis.features import account_table, game_table
from engine_trace.config import load


def run(cfg, log=print):
    p, s = cfg["paths"], cfg["sample"]
    accounts = pd.read_csv(p["accounts"])
    accounts["account"] = accounts["id"].str.lower()
    lab = accounts[["account", "grp"]]
    games = pd.read_parquet(p["games"])
    sel, stats = select_games(games, accounts, cfg)
    log(f"games: {json.dumps(stats)}")

    if s.get("n_clean_engine"):
        accs = pd.Series(sel["account"].unique()).to_frame("account").merge(lab, on="account")
        keep = pd.concat([accs[accs["grp"] == "flagged"],
                          accs[accs["grp"] == "clean"].sample(s["n_clean_engine"], random_state=s["seed"])])
        sel = sel[sel["account"].isin(keep["account"])].copy()
    log(f"accounts for the engine: {sel.drop_duplicates('account').merge(lab)['grp'].value_counts().to_dict()}, "
        f"games: {len(sel)}")

    out = Path(p["processed"])
    mv = run_engine(sel, out / f"moves_d{cfg['engine']['depth']}", cfg, log=log)
    gt = game_table(sel)
    gt.to_parquet(out / "games.parquet", index=False)
    for N in cfg["features"]["n_games"]:
        acc = account_table(mv, gt, N, cfg).merge(lab, on="account")
        acc["y"] = (acc["grp"] == "flagged").astype(int)
        acc.to_parquet(out / f"accounts_n{N}.parquet", index=False)
        log(f"N = {N}: {len(acc)} accounts, {int(acc['y'].sum())} flagged -> {out / f'accounts_n{N}.parquet'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run(load(args.config))


if __name__ == "__main__":
    main()
