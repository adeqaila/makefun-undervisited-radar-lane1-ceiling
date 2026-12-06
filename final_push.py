#!/usr/bin/env python3
"""Final push vs the 0.5050 benchmark (Meguri rebuild2, Yuko-verified).

T1 per-track logistic fails Pareto ONLY on p03 in LOO: g33998 is
NEW-track #5 in the p03 fold, and the percentile merge (42 NEW vs
~160 MATURE games) buries it at merged rank ~11, while v23's
rank-sum puts it at merged rank 3. Two targeted repairs, both with
honest 12-fold LOO:

  B1 blend: final pct = (1-a)*v23_pct + a*T1_pct, a in {0.25, 0.5}.
  B2 reduced NEW features: drop noisy NEW-track columns
     (rising, slope, late_mom, peak_pos, half_growth) from the NEW
     model only; MATURE model unchanged.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (CASES, BREAKOUT_CASES, NONE_CASES, ELIGIBLE, load_all,
                  score_picks, signals, platform)
from logit import (FEAT_NAMES, train_logit, build_case_matrix,
                   summarize_loo)
from learned2 import (_track_matrices, fit_per_track, rank_per_track,
                      v23_percentiles, _week_k)


def t1_percentiles(data, cid, wn, wm):
    """T1 merged percentile (0=best) per game."""
    Xn, _, idn, Xm, _, idm = _track_matrices(data, cid)
    pct = {}
    for X, ids, w in ((Xn, idn, wn), (Xm, idm, wm)):
        if len(ids) == 0 or w is None:
            continue
        sc = np.column_stack([X, np.ones(X.shape[0])]) @ w
        order = sorted(range(len(ids)), key=lambda i: (-sc[i], ids[i]))
        for pos, i in enumerate(order):
            pct[ids[i]] = pos / max(len(ids) - 1, 1)
    return pct


def rank_blend(data, cid, wn, wm, alpha):
    k = _week_k(data, cid)
    if k == 0:
        return []
    tp = t1_percentiles(data, cid, wn, wm)
    vp, _ = v23_percentiles(data, cid)
    ids = list(tp.keys())
    blend = {gid: (1 - alpha) * vp[gid] + alpha * tp[gid] for gid in ids}
    ordered = sorted(ids, key=lambda gid: (blend[gid], gid))
    return ordered[:k]


def loo_blend(data, alpha):
    per = {}
    for cid in ["p%02d" % i for i in range(1, 13)]:
        tr = ["p%02d" % i for i in range(1, 13) if "p%02d" % i != cid]
        wn, wm = fit_per_track(data, cases=tr)
        picks = rank_blend(data, cid, wn, wm, alpha)
        sc = score_picks(picks, data[cid]["breakouts"])
        per[cid] = {"score": sc, "picks": picks,
                    "pass": sc >= data[cid]["bar"] - 1e-9}
    wn, wm = fit_per_track(data)
    picks = rank_blend(data, "ex1", wn, wm, alpha)
    per["ex1"] = {"score": score_picks(picks, data["ex1"]["breakouts"]),
                  "picks": picks, "pass": picks == ["g114"]}
    return per


# ---- B2: reduced NEW features ----
DROP_NEW = {"rising", "slope", "late_mom", "peak_pos", "half_growth"}
KEEP_IDX = [i for i, n in enumerate(FEAT_NAMES) if n not in DROP_NEW]
# build_case_matrix columns: 19 feats + is_new + peak_flag
NEW_COLS = KEEP_IDX + [19, 20]


def fit_per_track_reduced(data, lam=0.2, cases=None):
    cases = cases or ["p%02d" % i for i in range(1, 13)]
    Xn, yn, Xm, ym = [], [], [], []
    for cid in cases:
        a, b, _, c, d, _ = _track_matrices(data, cid)
        Xn.append(a[:, NEW_COLS])
        yn.append(b)
        Xm.append(c)
        ym.append(d)
    wn = train_logit(np.vstack(Xn), np.concatenate(yn), lam=lam)
    wm = train_logit(np.vstack(Xm), np.concatenate(ym), lam=lam)
    return wn, wm


def rank_per_track_reduced(data, cid, wn, wm):
    k = _week_k(data, cid)
    if k == 0:
        return []
    Xn, _, idn, Xm, _, idm = _track_matrices(data, cid)
    pct = {}
    for X, ids, w, cols in ((Xn, idn, wn, NEW_COLS), (Xm, idm, wm, None)):
        if len(ids) == 0:
            continue
        Xx = X[:, cols] if cols is not None else X
        sc = np.column_stack([Xx, np.ones(Xx.shape[0])]) @ w
        order = sorted(range(len(ids)), key=lambda i: (-sc[i], ids[i]))
        for pos, i in enumerate(order):
            pct[ids[i]] = pos / max(len(ids) - 1, 1)
    ordered = sorted(pct, key=lambda gid: (pct[gid], gid))
    return ordered[:k]


def loo_reduced(data):
    per = {}
    for cid in ["p%02d" % i for i in range(1, 13)]:
        tr = ["p%02d" % i for i in range(1, 13) if "p%02d" % i != cid]
        wn, wm = fit_per_track_reduced(data, cases=tr)
        picks = rank_per_track_reduced(data, cid, wn, wm)
        sc = score_picks(picks, data[cid]["breakouts"])
        per[cid] = {"score": sc, "picks": picks,
                    "pass": sc >= data[cid]["bar"] - 1e-9}
    wn, wm = fit_per_track_reduced(data)
    picks = rank_per_track_reduced(data, "ex1", wn, wm)
    per["ex1"] = {"score": score_picks(picks, data["ex1"]["breakouts"]),
                  "picks": picks, "pass": picks == ["g114"]}
    return per


def fit_full_reduced(data):
    wn, wm = fit_per_track_reduced(data)
    per = {}
    for cid in CASES:
        picks = rank_per_track_reduced(data, cid, wn, wm)
        sc = score_picks(picks, data[cid]["breakouts"])
        per[cid] = {"score": sc, "picks": picks,
                    "pass": sc >= data[cid]["bar"] - 1e-9}
    return per


if __name__ == "__main__":
    data = load_all()
    for alpha in (0.25, 0.5):
        per = loo_blend(data, alpha)
        print(f"B1 blend a={alpha} LOO :",
              json.dumps(summarize_loo(per), sort_keys=True))
    per_fit = fit_full_reduced(data)
    print("B2 reduced-NEW FIT :",
          json.dumps(summarize_loo(per_fit), sort_keys=True))
    per = loo_reduced(data)
    print("B2 reduced-NEW LOO :",
          json.dumps(summarize_loo(per), sort_keys=True))
