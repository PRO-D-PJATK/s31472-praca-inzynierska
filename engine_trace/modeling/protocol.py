import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from engine_trace.modeling.models import grid, make, score


def match_clean(fl, cl, rng, width=100):
    """Clean accounts 1:1 to the flagged ones, from the same 100-point rating bands (without replacement)."""
    cb = np.floor(cl["B3"].to_numpy() / width).astype(int)
    free = np.ones(len(cl), bool)
    pick = []
    for b in rng.permutation(np.floor(fl["B3"].to_numpy() / width).astype(int)):
        d = np.where(free, np.abs(cb - b), 10 ** 9)
        cand = np.flatnonzero(d == d.min())
        j = rng.choice(cand)
        free[j] = False
        pick.append(j)
    return cl.iloc[pick]


def pr_auc(y, s, pi):
    """PR-AUC with clean accounts weighted so that flagged ones are a share pi of the test set."""
    y = np.asarray(y)
    npos, nneg = y.sum(), len(y) - y.sum()
    w = np.where(y == 1, 1.0, npos / nneg * (1 - pi) / pi)
    return average_precision_score(y, s, sample_weight=w)


def metrics(y, s, pi):
    """PR-AUC (weighted), recall at 1% false positives, ROC-AUC."""
    y = np.asarray(y)
    s = np.asarray(s)
    fpr, tpr, _ = roc_curve(y, s)
    return dict(pr_auc=pr_auc(y, s, pi), rec_1fpr=tpr[fpr <= 0.01].max(), roc_auc=roc_auc_score(y, s))


def splits(acc, seed, ev, width):
    """(fold, training part matched by rating, test indices) for one repetition."""
    y = acc["y"].to_numpy()
    if ev["mode"] == "cv":
        outer = StratifiedKFold(ev["k_outer"], shuffle=True, random_state=seed)
        parts = list(outer.split(acc, y))
    elif ev["mode"] == "holdout":
        rng0 = np.random.default_rng(seed)
        fl, cl = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if len(fl) <= ev["test_flagged"] or len(cl) < ev["test_clean"] + len(fl) - ev["test_flagged"]:
            raise ValueError(f"too few accounts for the split: {len(fl)} flagged, {len(cl)} clean")
        te = np.sort(np.concatenate([rng0.choice(fl, ev["test_flagged"], replace=False),
                                     rng0.choice(cl, ev["test_clean"], replace=False)]))
        parts = [(np.setdiff1d(np.arange(len(acc)), te), te)]
    else:
        raise ValueError(f"unknown evaluation mode: {ev['mode']}")
    for fold, (tr, te) in enumerate(parts):
        rng = np.random.default_rng(1000 * seed + fold)
        T = acc.iloc[tr]
        T = pd.concat([T[T["y"] == 1], match_clean(T[T["y"] == 1], T[T["y"] == 0], rng, width)])
        yield fold, T, te


def _inner(spec, p, seed, T, yt, inner, mcfg):
    ap, auc = [], []
    for it, va in inner:
        sc = score(make(spec, p, seed, mcfg).fit(T.iloc[it], yt[it]), T.iloc[va])
        ap.append(average_precision_score(yt[va], sc))
        auc.append(roc_auc_score(yt[va], sc))
    return np.mean(ap), np.std(ap), np.mean(auc)


def run_protocol(acc, cfg, log=print, keep_grid=False):
    """Out-of-fold test scores for every variant, plus chosen settings for every split."""
    mcfg, ev = cfg["models"], cfg["evaluation"]
    variants = mcfg["variants"]
    acc = acc.reset_index(drop=True)
    oof, cv, grid_rows = [], [], []
    for seed in ev["seeds"]:
        t0 = time.time()
        for fold, T, te in splits(acc, seed, ev, mcfg["rule"]["band_width"]):
            yt = T["y"].to_numpy()
            inner = list(StratifiedKFold(ev["k_inner"], shuffle=True, random_state=seed).split(T, yt))
            Xte = acc.iloc[te]
            for vname, spec in variants.items():
                g = grid(spec, mcfg)
                ts = time.time()
                res = [(*_inner(spec, p, seed, T, yt, inner, mcfg), p) for p in g]
                best = max(res, key=lambda r: r[0])
                t_tune = time.time() - ts
                ts = time.time()
                model = make(spec, best[3], seed, mcfg).fit(T, yt)
                t_fit = time.time() - ts
                s_tr = score(model, T)
                ts = time.time()
                s = score(model, Xte)
                t_pred = time.time() - ts
                oof.append(pd.DataFrame(dict(seed=seed, fold=fold, variant=vname, account=Xte["account"].to_numpy(),
                                             y=Xte["y"].to_numpy(), s=s)))
                cols = mcfg["feature_sets"][spec.get("features", "B")]
                extra = {}
                if spec["model"] == "lr":
                    extra = dict(zip(["coef_" + c for c in cols], model.named_steps["m"].coef_[0]))
                if spec["model"] == "lgbm":
                    imp = model.named_steps["m"].booster_.feature_importance("gain")
                    extra = dict(zip(["gain_" + c for c in cols], imp / imp.sum()))
                cv.append(dict(seed=seed, fold=fold, variant=vname, cv_mean=best[0], cv_sd=best[1], cv_auc=best[2],
                               train_ap=average_precision_score(yt, s_tr), train_auc=roc_auc_score(yt, s_tr),
                               test_auc=roc_auc_score(Xte["y"], s), params=str(best[3]), n_train=len(T),
                               n_test=len(te), t_tune=t_tune, t_fit=t_fit, t_pred=t_pred, n_configs=len(g), **extra))
                if keep_grid and len(g) > 1:
                    for r in res:
                        grid_rows.append(dict(seed=seed, fold=fold, variant=vname, ap=r[0], ap_sd=r[1], auc=r[2], **r[3]))
        log(f"repetition {seed}: {time.time() - t0:.0f} s")
    return pd.concat(oof, ignore_index=True), pd.DataFrame(cv), pd.DataFrame(grid_rows)


def per_seed(oof, pi):
    rows = []
    for (v, seed), d in oof.groupby(["variant", "seed"], sort=False):
        rows.append(dict(variant=v, seed=seed, **metrics(d["y"], d["s"], pi)))
    return pd.DataFrame(rows)


def boot_ci(oof, variant, pi, n_boot=1000):
    """95% bootstrap interval of PR-AUC (test accounts drawn with replacement, every repetition)."""
    v = []
    for seed, d in oof[oof["variant"] == variant].groupby("seed"):
        y, s = d["y"].to_numpy(), d["s"].to_numpy()
        rng = np.random.default_rng(100 + seed)
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            v.append(pr_auc(y[i], s[i], pi))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_diff(oof, a, b, pi, n_boot=1000):
    """PR-AUC difference a - b on the same test accounts: mean, min, max over repetitions and bootstrap interval."""
    diffs, per = [], []
    for seed, d in oof.groupby("seed"):
        da = d[d["variant"] == a].set_index("account")
        db = d[d["variant"] == b].set_index("account").loc[da.index]
        y, sa, sb = da["y"].to_numpy(), da["s"].to_numpy(), db["s"].to_numpy()
        per.append(pr_auc(y, sa, pi) - pr_auc(y, sb, pi))
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() == 0:
                continue
            diffs.append(pr_auc(y[i], sa[i], pi) - pr_auc(y[i], sb[i], pi))
    return dict(a=a, b=b, mean=np.mean(per), min=np.min(per), max=np.max(per),
                lo=np.percentile(diffs, 2.5), hi=np.percentile(diffs, 97.5))
