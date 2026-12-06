#!/usr/bin/env python3
"""Learned-model round 2: per-track logistic, stacking, ensemble.

Motivation (lab diagnosis #1): favshare/session are ANTI-correlated
with true newborn breakouts, but help in the mature track. A single
global logistic cannot express "fav helps in MATURE, hurts in NEW".
Candidates (all with honest 12-fold LOO — train on 11, test on 1):

  T1 per-track logistic: separate L2 logistic models for NEW (f3==0)
     and MATURE (f3>0) games; rank within track by model score, merge
     by within-track percentile (v23-style merge), dead gate + trap
     drop + lengths 6/6/10 identical.
  T2 stacking: global logistic + v23 merged percentile as extra feature.
  T3 ensemble: rank = (1-a)*v23_percentile + a*logistic_percentile,
     a in {0.25, 0.5, 0.75}; logistic trained per fold (honest part),
     v23 part is a fixed rule (designed on all data — noted as caveat).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (CASES, BREAKOUT_CASES, NONE_CASES, ELIGIBLE, V23,
                  load_all, score_picks, signals, platform, track_pct)
from logit import (_raw_feats, FEAT_NAMES, train_logit, build_case_matrix,
                   summarize_loo)


def v23_percentiles(data, cid):
    """v23 merged percentile (0=best) per eligible non-trap game."""
    snap = data[cid]["snap"]
    rows = []
    for g in snap["games"]:
        try:
            visits = int(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE:
            continue
        s = signals(g)
        if s["trap"]:
            continue
        rows.append(s)
    new = [r for r in rows if r["f3"] == 0]
    mat = [r for r in rows if r["f3"] > 0]
    pct = {}
    if new:
        pct.update(track_pct(new, V23["new_w"]))
    if mat:
        pct.update(track_pct(mat, V23["mat_w"]))
    for r in rows:
        if r["peak_iso"] > V23["peak_thr"]:
            pct[r["id"]] = min(1.0, pct[r["id"]] + V23["peak_pen"])
    return pct, [r["id"] for r in rows]


def _week_k(data, cid):
    snap = data[cid]["snap"]
    g3, g77 = platform(snap.get("games") or [])
    if g3 < 1.08 and g77 < 0.07:
        return 0
    return 6 if g3 < 1.28 else (6 if g3 < 1.48 else 10)


# ---------------- T1: per-track logistic ----------------

def _track_matrices(data, cid):
    """Return (X_new, y_new, ids_new, X_mat, y_mat, ids_mat) using the
    within-snapshot percentile features from logit.build_case_matrix
    (which drops traps and returns ids)."""
    X, y, ids = build_case_matrix(data, cid)
    snap = data[cid]["snap"]
    is_new = {}
    for g in snap["games"]:
        s = signals(g)
        is_new[s["id"]] = (s["f3"] == 0)
    new_idx = [i for i, gid in enumerate(ids) if is_new.get(gid)]
    mat_idx = [i for i, gid in enumerate(ids) if not is_new.get(gid)]
    return (X[new_idx], y[new_idx], [ids[i] for i in new_idx],
            X[mat_idx], y[mat_idx], [ids[i] for i in mat_idx])


def fit_per_track(data, lam=0.2, cases=None):
    cases = cases or ["p%02d" % i for i in range(1, 13)]
    Xn, yn, Xm, ym = [], [], [], []
    for cid in cases:
        a, b, _, c, d, _ = _track_matrices(data, cid)
        Xn.append(a)
        yn.append(b)
        Xm.append(c)
        ym.append(d)
    wn = train_logit(np.vstack(Xn), np.concatenate(yn), lam=lam) \
        if sum(len(x) for x in Xn) else None
    wm = train_logit(np.vstack(Xm), np.concatenate(ym), lam=lam) \
        if sum(len(x) for x in Xm) else None
    return wn, wm


def rank_per_track(data, cid, wn, wm):
    k = _week_k(data, cid)
    if k == 0:
        return []
    Xn, _, idn, Xm, _, idm = _track_matrices(data, cid)
    pct = {}
    for X, ids, w in ((Xn, idn, wn), (Xm, idm, wm)):
        if len(ids) == 0 or w is None:
            continue
        sc = np.column_stack([X, np.ones(X.shape[0])]) @ w
        order = sorted(range(len(ids)), key=lambda i: (-sc[i], ids[i]))
        for pos, i in enumerate(order):
            pct[ids[i]] = pos / max(len(ids) - 1, 1)
    ordered = sorted(pct, key=lambda gid: (pct[gid], gid))
    return ordered[:k]


# ---------------- T2: stacking (v23 pct as a feature) ----------------

def fit_stack(data, lam=0.2, cases=None):
    cases = cases or ["p%02d" % i for i in range(1, 13)]
    Xs, ys = [], []
    for cid in cases:
        X, y, ids = build_case_matrix(data, cid)
        pct, _ = v23_percentiles(data, cid)
        vcol = np.array([1.0 - pct[gid] for gid in ids]).reshape(-1, 1)
        Xs.append(np.column_stack([X, vcol]))
        ys.append(y)
    return train_logit(np.vstack(Xs), np.concatenate(ys), lam=lam)


def rank_stack(data, cid, w):
    k = _week_k(data, cid)
    if k == 0:
        return []
    X, y, ids = build_case_matrix(data, cid)
    pct, _ = v23_percentiles(data, cid)
    vcol = np.array([1.0 - pct[gid] for gid in ids]).reshape(-1, 1)
    Xa = np.column_stack([X, vcol])
    sc = np.column_stack([Xa, np.ones(Xa.shape[0])]) @ w
    order = sorted(range(len(ids)), key=lambda i: (-sc[i], ids[i]))
    return [ids[i] for i in order[:k]]


# ---------------- T3: ensemble ----------------

def rank_ensemble(data, cid, w_logit, alpha):
    k = _week_k(data, cid)
    if k == 0:
        return []
    X, y, ids = build_case_matrix(data, cid)
    sc = np.column_stack([X, np.ones(X.shape[0])]) @ w_logit
    order = sorted(range(len(ids)), key=lambda i: (-sc[i], ids[i]))
    lpct = {gid: pos / max(len(ids) - 1, 1)
            for pos, i in enumerate(order) for gid in [ids[i]]}
    vpct, _ = v23_percentiles(data, cid)
    blend = {gid: (1 - alpha) * vpct[gid] + alpha * lpct[gid]
             for gid in ids}
    ordered = sorted(ids, key=lambda gid: (blend[gid], gid))
    return ordered[:k]


def eval_rank_fn(data, fn, cases=None):
    cases = cases or CASES
    per = {}
    for cid in cases:
        picks = fn(data, cid)
        sc = score_picks(picks, data[cid]["breakouts"])
        per[cid] = {"score": sc, "picks": picks,
                    "pass": sc >= data[cid]["bar"] - 1e-9}
    return per


def loo_rank_fn(data, fit_fn, rank_fn):
    """Generic LOO: fit_fn(data, train_cases) -> model;
    rank_fn(data, cid, model) -> picks."""
    per = {}
    for cid in ["p%02d" % i for i in range(1, 13)]:
        tr = ["p%02d" % i for i in range(1, 13) if "p%02d" % i != cid]
        model = fit_fn(data, cases=tr)
        picks = rank_fn(data, cid, model)
        sc = score_picks(picks, data[cid]["breakouts"])
        per[cid] = {"score": sc, "picks": picks,
                    "pass": sc >= data[cid]["bar"] - 1e-9}
    model_full = fit_fn(data, cases=["p%02d" % i for i in range(1, 13)])
    picks = rank_fn(data, "ex1", model_full)
    per["ex1"] = {"score": score_picks(picks, data["ex1"]["breakouts"]),
                  "picks": picks, "pass": picks == ["g114"]}
    return per


if __name__ == "__main__":
    from logit import fit_all
    data = load_all()

    # T1 per-track
    wn, wm = fit_per_track(data)
    per_fit = eval_rank_fn(data, lambda d, c: rank_per_track(d, c, wn, wm))
    per_loo = loo_rank_fn(data, fit_per_track,
                          lambda d, c, m: rank_per_track(d, c, m[0], m[1]))
    print("T1 per-track FIT :", json.dumps(summarize_loo(per_fit), sort_keys=True))
    print("T1 per-track LOO :", json.dumps(summarize_loo(per_loo), sort_keys=True))

    # T2 stacking
    w = fit_stack(data)
    per_fit = eval_rank_fn(data, lambda d, c: rank_stack(d, c, w))
    per_loo = loo_rank_fn(data, fit_stack,
                          lambda d, c, m: rank_stack(d, c, m))
    print("T2 stack FIT :", json.dumps(summarize_loo(per_fit), sort_keys=True))
    print("T2 stack LOO :", json.dumps(summarize_loo(per_loo), sort_keys=True))

    # T3 ensemble (logistic = global C4-repro weights)
    for alpha in (0.25, 0.5, 0.75):
        w_full = fit_all(data, lam=0.2)
        per_fit = eval_rank_fn(
            data, lambda d, c: rank_ensemble(d, c, w_full, alpha))
        per_loo = loo_rank_fn(
            data, lambda d, cases: fit_all(d, lam=0.2, cases=cases),
            lambda d, c, m: rank_ensemble(d, c, m, alpha))
        print(f"T3 ensemble a={alpha} FIT :",
              json.dumps(summarize_loo(per_fit), sort_keys=True))
        print(f"T3 ensemble a={alpha} LOO :",
              json.dumps(summarize_loo(per_loo), sort_keys=True))
