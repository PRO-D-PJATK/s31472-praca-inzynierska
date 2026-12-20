"""Rysunek do zadania 8: krzywe uczenia i ROC-AUC po kolejnych drzewach (zad8_rys1.svg).

Uruchomienie z katalogu glownego repozytorium, po python -m engine_trace.analysis.run --config config/pilot.yaml:

    python notebooks/zad8_krzywe.py

Foldy testowe nie sa tu uzywane. Wszystko liczone jest na 125 podzialach czesci uczacej na foldy
wewnetrzne (5 powtorzen x 5 foldow zewnetrznych x 5 foldow wewnetrznych).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from engine_trace.config import load  # noqa: E402
from engine_trace.modeling.models import make, score  # noqa: E402
from engine_trace.modeling.protocol import match_clean  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ustawienia LightGBM z najlepszym srednim PR-AUC w walidacji wewnetrznej (grid.csv z przebiegu pilot)
BEST = dict(num_leaves=7, learning_rate=0.03, n_estimators=300, min_child_samples=30)
FRACS = [0.25, 0.5, 0.75, 1.0]
C_BK, C_B, C_LR = "#f47230", "#257de0", "#8a8a8a"


def curves(acc, cfg):
    mcfg, ev = cfg["models"], cfg["evaluation"]
    y = acc["y"].to_numpy()
    specs = {"lgbm_bk": {"model": "lgbm", "features": "BK"}, "lgbm_b": {"model": "lgbm", "features": "B"},
             "lr": {"model": "lr", "features": "B"}}
    params = {"lgbm_bk": BEST, "lgbm_b": BEST, "lr": {"C": 1.0}}
    lc, rounds = [], {k: [] for k in ("train_bk", "val_bk", "train_b", "val_b")}
    for seed in ev["seeds"]:
        outer = StratifiedKFold(ev["k_outer"], shuffle=True, random_state=seed)
        for fold, (tr, _) in enumerate(outer.split(acc, y)):
            rng = np.random.default_rng(1000 * seed + fold)
            T = acc.iloc[tr]
            T = pd.concat([T[T.y == 1], match_clean(T[T.y == 1], T[T.y == 0], rng, mcfg["rule"]["band_width"])])
            for it, va in StratifiedKFold(ev["k_inner"], shuffle=True, random_state=seed).split(T, T.y):
                Ttr, Tva = T.iloc[it], T.iloc[va]
                # krzywe uczenia: czesc foldu uczacego (warstwowo), ocena na foldzie walidacyjnym
                for f in FRACS:
                    r2 = np.random.default_rng([seed, fold, int(f * 100)])
                    idx = np.concatenate([r2.choice(np.flatnonzero(Ttr.y.to_numpy() == c),
                                                    int(round(f * (Ttr.y == c).sum())), replace=False) for c in (0, 1)])
                    S = Ttr.iloc[idx]
                    for name, spec in specs.items():
                        mdl = make(spec, params[name], seed, mcfg).fit(S, S.y.to_numpy())
                        lc.append(dict(model=name, frac=f, n=len(S), seed=seed,
                                       train=roc_auc_score(S.y, score(mdl, S)), val=roc_auc_score(Tva.y, score(mdl, Tva))))
                # ROC-AUC po kazdym drzewie
                for fs, sfx in (("BK", "bk"), ("B", "b")):
                    cols = mcfg["feature_sets"][fs]
                    m = LGBMClassifier(random_state=seed, **mcfg["lgbm_fixed"], **BEST)
                    Xa, Xv = Ttr[cols].to_numpy(float), Tva[cols].to_numpy(float)
                    m.fit(Xa, Ttr.y, eval_X=(Xa, Xv), eval_y=(Ttr.y, Tva.y), eval_names=["tr", "va"], eval_metric="auc")
                    rounds["train_" + sfx].append(m.evals_result_["tr"]["auc"])
                    rounds["val_" + sfx].append(m.evals_result_["va"]["auc"])
    lc = pd.DataFrame(lc).groupby(["model", "frac"]).agg(n=("n", "mean"), train=("train", "mean"),
                                                          val=("val", "mean")).reset_index()
    br = pd.DataFrame({k: np.mean(v, axis=0) for k, v in rounds.items()})
    br.insert(0, "it", np.arange(1, len(br) + 1))
    return lc, br


def pick_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Latin Modern Roman", "CMU Serif", "New Computer Modern"):
        if name in installed:
            return name
    return "DejaVu Serif"


def draw(lc, br, path):
    plt.rcParams.update({
        "font.family": pick_font(), "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "xtick.direction": "out", "ytick.direction": "out", "svg.fonttype": "path", "mathtext.fontset": "cm",
    })
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), sharey=True, gridspec_kw=dict(wspace=0.08))
    for m, c, mk in [("lgbm_bk", C_BK, "o"), ("lr", C_LR, "s")]:
        d = lc[lc.model == m].sort_values("n")
        a.plot(d.n, d.train, color=c, ls="--", marker=mk, ms=4, mfc="white", lw=1.2)
        a.plot(d.n, d.val, color=c, ls="-", marker=mk, ms=4, lw=1.6)
    a.axhline(0.5, color="#6B6B6B", lw=0.8, ls=":")
    a.set_xlabel("Liczba kont uczących")
    a.set_ylabel("ROC-AUC")
    a.set_xticks(sorted(lc.n.round().astype(int).unique()))
    a.set_ylim(0.47, 0.95)
    a.margins(x=0.05)
    a.set_title("Duża luka tylko u LightGBM")
    for col, c, ls in [("train_bk", C_BK, "--"), ("val_bk", C_BK, "-"), ("train_b", C_B, "--"), ("val_b", C_B, "-")]:
        b.plot(br.it, br[col], color=c, ls=ls, lw=1.6 if ls == "-" else 1.2)
    b.axhline(0.5, color="#6B6B6B", lw=0.8, ls=":")
    b.set_xlabel("Liczba drzew")
    b.set_xticks([1, 100, 200, 300])
    b.margins(x=0.02)
    b.set_title("Więcej drzew pomaga głównie w uczeniu")
    for ax, letter, dx in ((a, "a", -0.18), (b, "b", -0.06)):
        ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    handles = [Line2D([], [], color=C_BK, marker="o", lw=1.6, ms=4, label="LightGBM na B+K"),
               Line2D([], [], color=C_B, lw=1.6, label="LightGBM na B"),
               Line2D([], [], color=C_LR, marker="s", lw=1.6, ms=4, label="regresja na B"),
               Line2D([], [], color="#333333", ls="--", lw=1.2, label="uczenie"),
               Line2D([], [], color="#333333", ls="-", lw=1.6, label="walidacja")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), handlelength=2.2,
               columnspacing=1.4)
    fig.subplots_adjust(bottom=0.27)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/pilot.yaml")
    ap.add_argument("--out", default="notebooks/rys")
    args = ap.parse_args()
    cfg = load(args.config)
    acc = pd.read_parquet(Path(cfg["paths"]["processed"]) / "accounts_n10.parquet").reset_index(drop=True)
    lc, br = curves(acc, cfg)
    print(lc.round(3).to_string(index=False))
    for k in (1, 43, 100, 300):
        print(k, br.loc[k - 1].round(3).to_dict())
    print("val B peak:", int(br.val_b.idxmax()) + 1, round(br.val_b.max(), 3))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    draw(lc, br, out / "zad8_rys1.svg")
    print("saved", out / "zad8_rys1.svg")


if __name__ == "__main__":
    main()
