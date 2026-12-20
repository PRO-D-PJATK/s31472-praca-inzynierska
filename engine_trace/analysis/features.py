import numpy as np
import pandas as pd


def game_table(sel):
    """Games seen from the account: rating, opponent, score, expected score."""
    g = sel.copy()
    w = g["color"] == "w"
    g["elo"] = np.where(w, g["WhiteElo"], g["BlackElo"]).astype(float)
    g["opp_elo"] = np.where(w, g["BlackElo"], g["WhiteElo"]).astype(float)
    g["opp"] = np.where(w, g["Black"], g["White"]).astype(str)
    g["opp"] = g["opp"].str.lower()
    pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
    s = g["Result"].map(pts)
    g["score"] = np.where(w, s, 1 - s)
    g["expected"] = 1 / (1 + 10 ** ((g["opp_elo"] - g["elo"]) / 400))
    return g[["account", "Site", "gi", "color", "elo", "opp_elo", "opp", "score", "expected", "TimeControl", "n_plies"]]


def account_table(mv, gt, N, cfg):
    """Features B1-B3 and K1-K4 from the first N games of every account."""
    f = cfg["features"]
    m = mv[(mv["gi"] <= N) & (mv["n_legal"] > 1) & (mv["best_cp"].abs() <= f["decided_cp"])].copy()
    m["agree"] = (m["uci"] == m["best_uci"]).astype(float)
    m["loss"] = (m["best_cp"] - m["played_cp"]).clip(0, f["loss_cap"])
    m["diff"] = m["best_cp"] - m["second_cp"]
    m["hard"] = m["diff"] >= f["hard_cp"]
    if f.get("hard_skip_recaptures_checks"):
        if "best_recapture" not in m:
            raise ValueError("Move table has no best_recapture/in_check columns. Run the engine stage again.")
        m["hard"] &= ~(m["best_recapture"].astype(bool) | m["in_check"].astype(bool))

    gb = m.groupby("account")
    out = pd.DataFrame({"B1": gb["agree"].mean(), "B2": gb["loss"].mean(), "n_moves": gb.size()})
    h = m[m["hard"]].groupby("account")
    out["K1"], out["K2"], out["n_hard"] = h["agree"].mean(), h["loss"].mean(), h.size()
    t = m[m["clk_before"] >= f["min_clock_s"]]
    mh = t[t["hard"]].groupby("account")["time_spent"].median()
    mo = t[~t["hard"]].groupby("account")["time_spent"].median()
    out["K3"] = mh / mo.replace(0, np.nan)
    out["K4"] = t.groupby("account")[["time_spent", "diff"]].apply(
        lambda d: d["time_spent"].corr(d["diff"], method="spearman") if len(d) >= 3 else np.nan)

    gg = gt[gt["gi"] <= N]
    out["B3"] = gg.groupby("account")["elo"].mean()
    # control variant: > 20% of games against one opponent, or score >= 25 pp below expected
    share = gg.groupby("account")["opp"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    gap = gg.groupby("account").apply(lambda d: d["score"].mean() - d["expected"].mean(), include_groups=False)
    out["manip"] = (share > f["manip_opponent_share"]) | (gap <= f["manip_score_gap"])
    return out.reset_index()
