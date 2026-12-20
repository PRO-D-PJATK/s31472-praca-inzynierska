import glob
import os
import re
import sys
import time
import zlib
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np
import pandas as pd

TOK = re.compile(r"\{[^}]*\}|[^\s{}]+")
CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")
NUM = re.compile(r"^\d+\.(\.\.)?$")
RES = {"1-0", "0-1", "1/2-1/2", "*"}


def parse_movetext(mt):
    """SAN moves and the clock after every half-move (None if missing)."""
    sans, clks = [], []
    for t in TOK.findall(mt or ""):
        if t[0] == "{":
            m = CLK.search(t)
            if m and sans and clks[-1] is None:
                clks[-1] = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
        elif NUM.match(t) or t in RES or t[0] == "$":
            continue
        else:
            t = re.sub(r"^\d+\.(\.\.)?", "", t).rstrip("?!")
            if t:
                sans.append(t)
                clks.append(None)
    return sans, clks


def select_games(games, accounts, cfg):
    """Game filters, then the first n games of every account in a random order (fixed seed)."""
    gcfg, f = cfg["games"], cfg["features"]
    n_games = max(f["n_games"])
    g = games.copy()
    g["w"], g["b"] = g["White"].str.lower(), g["Black"].str.lower()
    n0 = len(g)
    g = g.drop_duplicates("Site")
    keep = pd.Series(True, index=g.index)
    if gcfg.get("terminations"):
        if "Termination" not in g:
            sys.exit("No Termination column in the games. Add it in download.py or set games.terminations: null.")
        keep &= g["Termination"].isin(gcfg["terminations"])
    keep &= g["Result"].isin(["1-0", "0-1", "1/2-1/2"])
    keep &= pd.to_numeric(g["WhiteElo"], errors="coerce").notna() & pd.to_numeric(g["BlackElo"], errors="coerce").notna()
    keep &= g["TimeControl"].fillna("").str.match(r"^\d+\+\d+$")
    g = g[keep].copy()
    parsed = g["movetext"].map(parse_movetext)
    g["sans"] = parsed.map(lambda x: x[0])
    g["clks"] = parsed.map(lambda x: x[1])
    g["n_plies"] = g["sans"].map(len)
    full_clock = g["clks"].map(lambda c: len(c) > 0 and all(x is not None for x in c))
    g = g[(g["n_plies"] >= 2 * gcfg["min_full_moves"] - 1) & full_clock]

    acc = set(accounts["account"])
    rows = []
    for col in ("w", "b"):
        sub = g[g[col].isin(acc)]
        for r in sub.itertuples():
            rows.append((getattr(r, col), r.Site, col))
    ag = pd.DataFrame(rows, columns=["account", "Site", "color"]).sort_values(["account", "Site"])
    sel = []
    for a, d in ag.groupby("account", sort=True):
        if len(d) < n_games:
            continue
        rng = np.random.default_rng([f["order_seed"], zlib.crc32(a.encode())])
        d = d.iloc[rng.permutation(len(d))].head(n_games).copy()
        d["gi"] = np.arange(1, len(d) + 1)
        sel.append(d)
    sel = pd.concat(sel).merge(g.drop(columns=["w", "b"]), on="Site")
    stats = dict(games_in=n0, games_valid=len(g), accounts_listed=len(acc),
                 accounts_with_games=ag["account"].nunique(), accounts_selected=sel["account"].nunique())
    return sel, stats


_eng = None
_cfg = None


def _init(cfg):
    global _eng, _cfg
    _cfg = cfg
    _eng = chess.engine.SimpleEngine.popen_uci(cfg["engine"]["path"])
    _eng.configure({"Threads": 1, "Hash": cfg["engine"]["hash_mb"]})


def _cp(score):
    if score.is_mate():
        return 1000.0 if score.mate() > 0 else -1000.0
    return float(score.score())


def analyse_game(task):
    """Engine evaluation of one player's moves in one game. Returns rows of the move table."""
    cfg, eng = _cfg, _eng
    lim = chess.engine.Limit(depth=cfg["engine"]["depth"])
    skip, decided = cfg["features"]["skip_moves"], cfg["features"]["decided_cp"]
    base, inc = map(int, task["TimeControl"].split("+"))
    me = chess.WHITE if task["color"] == "w" else chess.BLACK
    board, out, n_search, t0, prev = chess.Board(), [], 0, time.time(), None
    sans, clks = task["sans"], task["clks"]
    for i, san in enumerate(sans):
        mv = board.parse_san(san)
        if board.turn == me and board.fullmove_number > skip:
            clk_before = clks[i - 2] if i >= 2 else float(base)
            row = dict(account=task["account"], Site=task["Site"], gi=task["gi"], ply=i + 1,
                       move_no=board.fullmove_number, uci=mv.uci(), clk_before=clk_before,
                       time_spent=max(0.0, clk_before - clks[i] + inc), n_legal=board.legal_moves.count(),
                       best_uci=None, best_cp=np.nan, second_cp=np.nan, played_cp=np.nan,
                       in_check=board.is_check(), best_recapture=False)
            if row["n_legal"] > 1:
                info = eng.analyse(board, lim, multipv=cfg["engine"]["multipv"], game=task["Site"])
                n_search += 1
                best = info[0]["pv"][0]
                row["best_uci"], row["best_cp"] = best.uci(), _cp(info[0]["score"].pov(me))
                row["best_recapture"] = (board.is_capture(best) and prev is not None
                                         and best.to_square == prev.to_square)
                sec = info[1]["pv"][0] if len(info) > 1 else None
                if sec is not None:
                    row["second_cp"] = _cp(info[1]["score"].pov(me))
                if mv == best:
                    row["played_cp"] = row["best_cp"]
                elif mv == sec:
                    row["played_cp"] = row["second_cp"]
                elif abs(row["best_cp"]) <= decided:
                    r = eng.analyse(board, lim, root_moves=[mv], game=task["Site"])
                    n_search += 1
                    row["played_cp"] = _cp(r["score"].pov(me))
            out.append(row)
        board.push(mv)
        prev = mv
    for r in out:
        r["game_sec"] = time.time() - t0
        r["game_searches"] = n_search
    return out


def check_engine(cfg):
    path, want = cfg["engine"]["path"], cfg["engine"]["expected_name"]
    if not path or not os.path.exists(path):
        sys.exit(f"Stockfish not found: {path}. Set engine.path in config/local.yaml.")
    eng = chess.engine.SimpleEngine.popen_uci(path)
    name = eng.id.get("name", "")
    eng.quit()
    if not name.startswith(want):
        sys.exit(f"Engine reports '{name}', expected '{want}'.")
    return name


def read_moves(out_dir, sel=None):
    files = sorted(glob.glob(os.path.join(out_dir, "part_*.parquet")))
    if not files:
        return pd.DataFrame()
    mv = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if sel is not None:
        key = set(zip(sel["account"], sel["Site"]))
        mv = mv[[k in key for k in zip(mv["account"], mv["Site"])]]
    return mv.drop_duplicates(["account", "Site", "ply"]).reset_index(drop=True)


def run_engine(sel, out_dir, cfg, chunk=100, log=print):
    """Analyses the selected games, saving every `chunk` games. Games already in out_dir are skipped."""
    os.makedirs(out_dir, exist_ok=True)
    done = set()
    for f in glob.glob(os.path.join(out_dir, "part_*.parquet")):
        d = pd.read_parquet(f, columns=["account", "Site"])
        done |= set(zip(d["account"], d["Site"]))
    tasks = [dict(account=r.account, Site=r.Site, gi=r.gi, color=r.color, TimeControl=r.TimeControl,
                  sans=r.sans, clks=r.clks) for r in sel.itertuples() if (r.account, r.Site) not in done]
    log(f"games to analyse: {len(tasks)} (already done: {len(sel) - len(tasks)})")
    if tasks:
        log(f"engine: {check_engine(cfg)}, depth {cfg['engine']['depth']}, {cfg['engine']['workers']} workers")
        k = len(glob.glob(os.path.join(out_dir, "part_*.parquet")))
        buf, t0, n = [], time.time(), 0
        with Pool(cfg["engine"]["workers"], initializer=_init, initargs=(cfg,)) as pool:
            for rows in pool.imap_unordered(analyse_game, tasks, chunksize=1):
                buf.extend(rows)
                n += 1
                if n % chunk == 0 or n == len(tasks):
                    pd.DataFrame(buf).to_parquet(os.path.join(out_dir, f"part_{k:04d}.parquet"))
                    k += 1
                    buf = []
                    log(f"{n}/{len(tasks)} games, {time.time() - t0:.0f} s")
    return read_moves(out_dir, sel)
