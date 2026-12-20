"""Stage 4: models and evaluation on the account tables.

python -m engine_trace.modeling.run --config config/pilot.yaml [--allow-dirty]

Creates runs/<date>_<commit>_<config>/ with config.yaml, commit.txt, metrics.csv (one row per model, feature set,
N and repetition), summary.csv, diffs.csv, cv.csv, grid.csv, predictions.parquet and log.txt.
"""

import argparse
from pathlib import Path

import pandas as pd

from engine_trace import runlog
from engine_trace.config import load
from engine_trace.modeling.protocol import boot_ci, boot_diff, per_seed, run_protocol


def run(cfg, out, log=print):
    ev, mcfg = cfg["evaluation"], cfg["models"]
    pi = ev["prevalence"]
    metrics, summary, diffs, cvs, grids, preds = [], [], [], [], [], []
    for N in cfg["features"]["n_games"]:
        acc = pd.read_parquet(Path(cfg["paths"]["processed"]) / f"accounts_n{N}.parquet")
        if cfg["control"]["exclude_manipulation"]:
            acc = acc[~acc["manip"]]
        log(f"N = {N}: {len(acc)} accounts, {int(acc['y'].sum())} flagged, mode {ev['mode']}")
        oof, cv, gr = run_protocol(acc, cfg, log=log, keep_grid=True)
        for d in (oof, cv, gr):
            d.insert(0, "n_games", N)
        preds.append(oof)
        cvs.append(cv)
        grids.append(gr)

        m = per_seed(oof, pi)
        spec = mcfg["variants"]
        m.insert(1, "model", m["variant"].map(lambda v: spec[v]["model"]))
        m.insert(2, "features", m["variant"].map(lambda v: spec[v].get("features", "B")))
        m.insert(0, "n_games", N)
        metrics.append(m)

        for v, d in m.groupby("variant", sort=False):
            lo, hi = boot_ci(oof, v, pi, ev["n_boot"])
            summary.append(dict(n_games=N, variant=v, pr_auc=d["pr_auc"].mean(), pr_auc_sd=d["pr_auc"].std(),
                                pr_auc_lo=lo, pr_auc_hi=hi, rec_1fpr=d["rec_1fpr"].mean(),
                                rec_1fpr_sd=d["rec_1fpr"].std(), roc_auc=d["roc_auc"].mean(),
                                roc_auc_sd=d["roc_auc"].std()))
        for a, b in ev.get("compare") or []:
            diffs.append(dict(n_games=N, **boot_diff(oof, a, b, pi, ev["n_boot"])))

    pd.concat(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(diffs).to_csv(out / "diffs.csv", index=False)
    pd.concat(cvs).to_csv(out / "cv.csv", index=False)
    pd.concat(grids).to_csv(out / "grid.csv", index=False)
    pd.concat(preds).to_parquet(out / "predictions.parquet", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log("\n" + pd.DataFrame(summary).round(3).to_string(index=False))
        if diffs:
            log("\n" + pd.DataFrame(diffs).round(3).to_string(index=False))
    log(f"results in {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    out = runlog.start(cfg, args.allow_dirty)
    run(cfg, out, runlog.Log(out / "log.txt"))


if __name__ == "__main__":
    main()
