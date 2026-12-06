#!/usr/bin/env python3
"""Lane 1 ceiling round — C4-style logistic ranker + LOO protocol.

Reproduces the lead lab's C4 design INDEPENDENTLY (no lab code seen):
logistic regression, L2 lambda=0.2, percentile features (high=better)
+ is_new + isolated-peak flag; dead gate + spike-trap drop identical
to v23; list lengths 6/6/10 (C4). Trained with scipy L-BFGS-B.

Also implements the honest LOO protocol: for each held-out case
p01..p12, train ONLY on the other 11 cases' eligible games, rank the
held-out case, score with the OFFICIAL formula (core.score_picks).
Per-fold held-out scores are the headline numbers — never the fit.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (CASES, BREAKOUT_CASES, NONE_CASES, ELIGIBLE, V23,
                  load_all, score_picks, signals, platform, med)

# ---- feature definitions: (name, raw-value function) ----
# Percentile features are oriented so HIGHER = more breakout-like.
# Raw values are ranked within the snapshot's eligible games.


def _raw_feats(s):
    d = s["daily"]
    last1 = d[-1] if d else 0
    rate3 = s["l3"] / 3.0
    late_mom = last1 / max(rate3, 1.0)
    return {
        "growth": s["growth"],
        "g77": s["g77"],
        "need": s["need"],
        "need7": s["need7"],
        "l3": s["l3"],
        "last1": float(last1),
        "late_mom": late_mom,
        "fav": s["fav"],
        "sess": s["sess"],
        "days_neg": s["days_neg"],
        "accel": s["accel"],
        "half_growth": s["half_growth"],
        "slope": s["slope"],
        "consist": s["consist"],
        "peak_pos": s["peak_pos"],
        "rising": s["rising"],
        "log_l3": s["log_l3"],
        "visits_neg": -math.log10(max(s["visits"], 1)),
        "peak_iso_neg": -s["peak_iso"],
    }


FEAT_NAMES = ["growth", "g77", "need", "need7", "l3", "last1", "late_mom",
              "fav", "sess", "days_neg", "accel", "half_growth", "slope",
              "consist", "peak_pos", "rising", "log_l3", "visits_neg",
              "peak_iso_neg"]


def _percentiles(rows):
    """rows: list of dicts of raw features. Returns matrix (n, n_feat)
    of midrank percentiles 0..1 (higher raw -> higher percentile)."""
    n = len(rows)
    X = np.zeros((n, len(FEAT_NAMES)))
    for j, name in enumerate(FEAT_NAMES):
        vals = np.array([r[name] for r in rows], dtype=float)
        order = np.argsort(vals, kind="stable")
        ranks = np.empty(n, dtype=float)
        # midrank for ties
        i = 0
        sv = vals[order]
        while i < n:
            k = i
            while k + 1 < n and sv[k + 1] == sv[i]:
                k += 1
            ranks[order[i:k + 1]] = (i + k) / 2.0
            i = k + 1
        X[:, j] = ranks / max(n - 1, 1)
    return X


def build_case_matrix(data, cid):
    """Feature matrix + labels + game rows for one case (eligible only,
    spike-trap games EXCLUDED here to match the v23/C4 drop rule —
    the ranker never sees them)."""
    snap = data[cid]["snap"]
    bo = set(data[cid]["breakouts"])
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
        rows.append((s, 1 if s["id"] in bo else 0))
    raws = [_raw_feats(s) for s, _ in rows]
    Xp = _percentiles(raws)
    is_new = np.array([1.0 if s["f3"] == 0 else 0.0 for s, _ in rows])
    peak_flag = np.array([1.0 if s["peak_iso"] > 2.0 else 0.0
                          for s, _ in rows])
    X = np.column_stack([Xp, is_new, peak_flag])
    y = np.array([lab for _, lab in rows], dtype=float)
    ids = [s["id"] for s, _ in rows]
    return X, y, ids


def train_logit(X, y, lam=0.2):
    """L2-penalised logistic regression (intercept unpenalised).

    Loss is the SUM log-loss over samples + lam * ||w||^2 (lab C4
    convention as reproduced: lam=0.2 in this form matches the lab
    fit numbers closely, incl. p03 = 0.3026 exactly).
    """
    n, d = X.shape
    Xb = np.column_stack([X, np.ones(n)])

    def nll(w):
        z = Xb @ w
        # stable log-loss
        ll = np.sum(y * z - np.logaddexp(0.0, z))
        return -ll + lam * float(w[:-1] @ w[:-1])

    def grad(w):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (p - y)
        g[:-1] += 2 * lam * w[:-1]
        return g

    res = minimize(nll, np.zeros(d + 1), jac=grad, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    return res.x


def predict_scores(X, w):
    Xb = np.column_stack([X, np.ones(X.shape[0])])
    return Xb @ w


def rank_case_logit(data, cid, w, k_quiet=6, k_normal=6, k_viral=10,
                    gate_g3=1.08, gate_g77=0.07, q_g3=1.28, n_g3=1.48):
    snap = data[cid]["snap"]
    g3, g77 = platform(snap.get("games") or [])
    if g3 < gate_g3 and g77 < gate_g77:
        return []
    k = k_quiet if g3 < q_g3 else (k_normal if g3 < n_g3 else k_viral)
    X, y, ids = build_case_matrix(data, cid)
    if len(ids) == 0:
        return []
    sc = predict_scores(X, w)
    order = sorted(range(len(ids)), key=lambda i: (-sc[i], ids[i]))
    return [ids[i] for i in order[:k]]


def fit_all(data, lam=0.2, cases=None):
    """Train on the given cases (default: all 12 p-cases)."""
    cases = cases or ["p%02d" % i for i in range(1, 13)]
    Xs, ys = [], []
    for cid in cases:
        X, y, _ = build_case_matrix(data, cid)
        Xs.append(X)
        ys.append(y)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    return train_logit(X, y, lam=lam)


def eval_weights(data, w, cases=None, **kw):
    cases = cases or CASES
    per = {}
    for cid in cases:
        if cid == "ex1":
            # ex1 has 2 games; run the same ranker (gate may fire: g3?)
            picks = rank_case_logit(data, cid, w, **kw)
        else:
            picks = rank_case_logit(data, cid, w, **kw)
        sc = score_picks(picks, data[cid]["breakouts"])
        per[cid] = {"score": sc, "picks": picks,
                    "pass": sc >= data[cid]["bar"] - 1e-9}
    return per


def summarize_loo(per):
    scores9 = [per[c]["score"] for c in BREAKOUT_CASES]
    scores12 = [per[c]["score"] for c in BREAKOUT_CASES + NONE_CASES]
    bars = {b: sum(1 for c in BREAKOUT_CASES if per[c]["score"] >= b - 1e-9)
            for b in (0.2, 0.4, 0.6)}
    return {"mean9": round(sum(scores9) / 9, 4),
            "mean12": round(sum(scores12) / 12, 4),
            "bars_breakout": bars,
            "bars_total": {b: bars[b] + 3 for b in bars},
            "none": sum(1 for c in NONE_CASES if per[c]["score"] >= 1.0 - 1e-9),
            "ex1": per["ex1"]["score"],
            "per_case": {c: round(per[c]["score"], 4) for c in
                         ["p%02d" % i for i in range(1, 13)]}}


def loo(data, lam=0.2, **kw):
    """Full LOO: 12 folds, train on 11, test on the held-out case."""
    folds = {}
    for cid in ["p%02d" % i for i in range(1, 13)]:
        train_cases = ["p%02d" % i for i in range(1, 13) if "p%02d" % i != cid]
        w = fit_all(data, lam=lam, cases=train_cases)
        picks = rank_case_logit(data, cid, w, **kw)
        sc = score_picks(picks, data[cid]["breakouts"])
        folds[cid] = {"score": sc, "picks": picks,
                      "pass": sc >= data[cid]["bar"] - 1e-9,
                      "n_train_games": sum(
                          build_case_matrix(data, c)[0].shape[0]
                          for c in train_cases)}
    # ex1 under the full-fit weights (diagnostic only, not a fold)
    w_full = fit_all(data, lam=lam)
    per = dict(folds)
    picks = rank_case_logit(data, "ex1", w_full, **kw)
    per["ex1"] = {"score": score_picks(picks, data["ex1"]["breakouts"]),
                  "picks": picks,
                  "pass": picks == ["g114"]}
    return per, w_full


if __name__ == "__main__":
    import sys
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    data = load_all()
    print(f"=== C4-style logistic, lambda={lam}, lengths 6/6/10 ===")
    w_full = fit_all(data, lam=lam)
    print("weights (feat order + is_new + peak_flag + intercept):")
    names = FEAT_NAMES + ["is_new", "peak_flag", "intercept"]
    for n, v in zip(names, w_full):
        print(f"  {n:14s} {v:+.3f}")
    per_fit = eval_weights(data, w_full)
    print("FIT-ON-ALL-12:", json.dumps(summarize_loo(per_fit), indent=1))
    per_loo, _ = loo(data, lam=lam)
    print("LOO:", json.dumps(summarize_loo(per_loo), indent=1))
    print("LOO per fold (held-out case score):")
    for c in ["p%02d" % i for i in range(1, 13)]:
        print(f"  {c}: {per_loo[c]['score']:.4f} "
              f"picks={per_loo[c]['picks']}")
