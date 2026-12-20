"""Wykresy do zadania 5 (EDA): rys1.svg i rys2.svg.

Uruchomienie z katalogu glownego repozytorium:

    python notebooks/eda_wykresy.py

Wejscie:
    --players  lista kont z liczba partii (domyslnie data/processed/players.parquet)
    --flags    odpowiedzi API Lichess w formacie NDJSON: plik albo folder z plikami
               (domyslnie data/raw/lichess_api/lichess_users_raw.jsonl)
    --out      folder na wykresy (domyslnie notebooks/rys)
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Kolory: czyste konta niebieskie, oflagowane pomaranczowe, linie pomocnicze szare
C_CLEAN = "#257de0"
C_FLAG = "#f47230"
C_GRAY = "#8a8a8a"


def pick_font():
    """Pierwszy zainstalowany font z listy. Latin Modern wyglada jak font dokumentu w Typst."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Latin Modern Roman", "CMU Serif", "New Computer Modern"):
        if name in installed:
            return name
    return "DejaVu Serif"  # jest zawsze, bo dostarcza go matplotlib


plt.rcParams.update({
    "font.family": pick_font(),
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#444444",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.5,
    "svg.fonttype": "path",
})


def load_flags(path):
    """Czyta odpowiedzi API (jedna linia = jedno konto) i zwraca tabele z flagami."""
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                user = json.loads(line)
                blitz = user.get("perfs", {}).get("blitz", {})
                rows.append({
                    "id": user["id"].lower(),
                    "tos": bool(user.get("tosViolation", False)),
                    "closed": bool(user.get("disabled", False)),
                    "rating": blitz.get("rating"),
                })
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    """95% przedzial ufnosci Wilsona dla odsetka k/n."""
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def int_axis(ax):
    """Os Y z liczbami calkowitymi (bez 2,5 itd.)."""
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


def rate_panel(ax, k, n, labels, mean_rate, title, xlabel):
    """Odsetek oflagowanych kont w grupach z 95% przedzialem Wilsona."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    lo, hi = wilson(k, n)
    x = np.arange(len(p))
    ax.errorbar(x, p * 100, yerr=[(p - lo) * 100, (hi - p) * 100], fmt="o", ms=3.5,
                color=C_FLAG, ecolor=C_FLAG, elinewidth=0.8, capsize=0)
    ax.axhline(mean_rate * 100, color=C_GRAY, lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks(x, labels, fontsize=6.8)
    ax.set_ylabel("Oflagowane konta [%]")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    int_axis(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", default="data/processed/players.parquet")
    ap.add_argument("--flags", default="data/raw/lichess_api/lichess_users_raw.jsonl")
    ap.add_argument("--out", default="notebooks/rys")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    players = pd.read_parquet(args.players)
    players["id"] = players["player"].str.lower()
    flags = load_flags(args.flags)

    # probka z flagami bez kont zamknietych; y = 1 dla kont oflagowanych
    d = flags.merge(players[["id", "games"]], on="id", how="inner")
    d = d[~d["closed"]].copy()
    d["y"] = d["tos"].astype(int)
    mean_rate = d["y"].mean()
    print(f"lista kont: {len(players)}, probka: {len(flags)}, bez zamknietych: {len(d)}, "
          f"oflagowane: {d['y'].sum()} ({mean_rate:.2%})")

    # ---------- Rysunek 1 ----------
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.05),
                            gridspec_kw={"width_ratios": [1.1, 1, 1], "wspace": 0.42})

    # (a) ile kont ma co najmniej N partii (cala lista kont)
    ax = axs[0]
    games = players["games"].to_numpy()
    xs = np.arange(6, games.max() + 1)
    counts = np.array([(games >= n).sum() for n in xs])
    ax.plot(xs, counts, color=C_CLEAN, lw=1.6)
    for n in (10, 20, 50):
        ax.plot([n], [(games >= n).sum()], "o", ms=4, color=C_CLEAN, mec="white", mew=0.8, zorder=3)
        print(f"konta z co najmniej {n} partiami: {(games >= n).sum()}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([6, 10, 20, 50, 100, 300], ["6", "10", "20", "50", "100", "300"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(5.5, 380)
    ax.set_ylim(1, 5e5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
    ax.set_xlabel("N (partie na konto)")
    ax.set_ylabel("Konta z co najmniej N partiami")
    ax.set_title("(a) Liczba kont a minimalne N", loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    # (b) rozklad rankingu blitz w obu grupach (udzial kont w przedzialach co 100 pkt)
    ax = axs[1]
    bins = np.arange(400, 3100, 100)
    for y, color, label, style in ((0, C_CLEAN, "czyste", "-"), (1, C_FLAG, "oflagowane", (0, (3, 1.5)))):
        r = d.loc[d["y"] == y, "rating"].dropna().astype(float).clip(400, 2999)
        h, edges = np.histogram(r, bins=bins)
        ax.step(edges[:-1], h / len(r) * 100, where="post", color=color, lw=1.2, ls=style, label=label)
    ax.set_xlabel("Ranking blitz")
    ax.set_ylabel("Udział kont [%]")
    ax.set_title("(b) Rozkład rankingu", loc="left")
    ax.set_ylim(0, 14.5)
    ax.legend(frameon=False, loc="upper left", handlelength=1.5, fontsize=6.5, borderaxespad=0.1)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    int_axis(ax)

    # (c) odsetek oflagowanych kont w przedzialach rankingu co 200 pkt (skrajne sklejone)
    band = (d["rating"] // 200 * 200).clip(800, 2200)
    g = d.groupby(band)["y"].agg(["size", "sum"])
    labels = [r"$<\!$10"] + [str(int(b) // 100) for b in g.index[1:-1]] + [r"$\geq\!$22"]
    rate_panel(axs[2], g["sum"], g["size"], labels, mean_rate,
               "(c) Oflagowane wg rankingu", "Ranking blitz (setki pkt)")
    axs[2].set_ylim(0, 4.5)
    print("przedzialy rankingu (konta, oflagowane):")
    print(g.to_string())

    fig.savefig(out / "rys1.svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ---------- Rysunek 2 ----------
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 1.95), gridspec_kw={"wspace": 0.38})

    # (a) udzial kont z co najmniej N partiami osobno w obu grupach
    ax = axs[0]
    xs = np.arange(6, 201)
    for y, color, label, style in ((0, C_CLEAN, "czyste", "-"), (1, C_FLAG, "oflagowane", (0, (3, 1.5)))):
        g_games = d.loc[d["y"] == y, "games"].to_numpy()
        share = [(g_games >= n).mean() * 100 for n in xs]
        ax.plot(xs, share, color=color, lw=1.3, ls=style, label=label)
    ax.set_xscale("log")
    ax.set_xticks([6, 10, 20, 50, 100, 200], ["6", "10", "20", "50", "100", "200"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(6, 200)
    ax.set_ylim(0, 102)
    ax.set_xlabel("N (partie na konto)")
    ax.set_ylabel("Konta z co najmniej N partiami [%]")
    ax.set_title("(a) Partie na konto w obu grupach", loc="left")
    ax.legend(frameon=False, loc="upper right", handlelength=1.5, fontsize=6.5)
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    # (b) odsetek oflagowanych wsrod kont z co najmniej N partiami
    ks, ns = [], []
    for n in (6, 10, 20, 50):
        s = d[d["games"] >= n]
        ks.append(s["y"].sum())
        ns.append(len(s))
        print(f"co najmniej {n} partii: {len(s)} kont, {s['y'].sum()} oflagowanych ({s['y'].mean():.2%})")
    rate_panel(axs[1], ks, ns, ["6", "10", "20", "50"], mean_rate,
               "(b) Oflagowane a minimalne N", "Co najmniej N partii")
    axs[1].set_ylim(0, 3.5)

    fig.savefig(out / "rys2.svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"zapisano {out / 'rys1.svg'} i {out / 'rys2.svg'}")


if __name__ == "__main__":
    main()
