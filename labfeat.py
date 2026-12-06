#!/usr/bin/env python3
"""Reproduce the LAB C4 exactly from the published spec (room seq 6029).

Step 1: score with the PUBLISHED fitted weights (6029 sec.6). If the fit
table (mean 0.5696) reproduces exactly, the feature construction is
confirmed. Step 2: 9-fold LOO (breakout-only stack, weights refit per
fold, L-BFGS-B maxiter 300, sum log-loss + 0.2*||w||^2, no bias penalty)
and compare with the lab LOO (mean9 0.4283).

Feature/flag/gate definitions are literal from seq 6029 sec.2-5.
Scoring uses the official formula via core.score_picks (verified
byte-exact vs the official checker).
"""
import json
import math
import os
import statistics
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import BREAKOUT_CASES, CASES, ELIGIBLE, load_all, score_picks

FEATURES = ["need", "need7", "growth7", "growth3", "accel", "last3",
            "last1", "rate3", "proj3", "xproj", "log_slope", "favshare",
            "session", "youth", "slope_rel", "cv7", "min_last3",
            "share3", "visits"]
COEF = [0.7603893139500488, 0.2797167176745922, -0.20695162278317916,
        0.3410473700706272, 0.9339461975217961, 0.6420734493523607,
        3.5909202813764507, 0.6420734493523607, 0.14050860501689016,
        -0.9142532797209424, -0.105089735156366, 1.6842993802261432,
        1.2404071226812998, 0.5923246000720855, 1.5062743855569092,
        0.6705636742975137, 0.6975109592904136, 0.6420734493523607,
        -1.4425916870380522]
COEF_IS_NEW = -1.053453668103275
COEF_ISOLATED = -1.779441240181883
BIAS = -10.209388917033813

LAB_FIT = {"ex1": 1.0, "p01": 0.1171, "p02": 0.1303, "p03": 0.3026,
           "p04": 0.3080, "p05": 0.4539, "p06": 0.6837, "p07": 0.5373,
           "p08": 0.7917, "p09": 0.5107, "p10": 1.0, "p11": 1.0, "p12": 1.0}
LAB_LOO = {"p01": 0.1171, "p02": 0.1303, "p03": 0.3026, "p04": 0.2987,
           "p05": 0.4539, "p06": 0.6837, "p07": 0.5430, "p08": 0.7632,
           "p09": 0.5622}


def _ols_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _game_raw(g):
    """Raw per-game values per 6029 sec.2. Returns dict or None if a
    functional field is missing (whole file then ranks empty)."""
    try:
        daily = [max(0, int(v)) for v in g["daily_visits"]]
        visits = max(0, int(g["visits"]))
        favorites = max(0, int(g["favorites"]))
        session = float(g["avg_session_min"])
        dsr_raw = g.get("days_since_release")
        dsr = -1 if dsr_raw is None else int(dsr_raw)
        gid = g["id"]
    except (KeyError, TypeError, ValueError):
        return None
    n = len(daily)
    first3 = sum(daily[0:3])
    last3 = sum(daily[-3:])
    first7 = sum(daily[0:7])
    last7 = sum(daily[-7:])
    prev3 = sum(daily[-6:-3]) if n >= 6 else sum(daily[0:3])
    last1 = daily[-1] if daily else 0
    growth7 = last7 / max(first7, 1)
    growth3 = last3 / max(first3, 1)
    accel = last3 / max(prev3, 1)
    need_den = max(100000 - visits, 1)
    rate3 = last3 / 3.0
    rate7 = last7 / 7.0
    need = (rate3 * 30) / need_den
    need7 = (rate7 * 30) / need_den
    proj3 = (visits + rate3 * 30) / 100000.0
    d7 = daily[-7:]
    mean7 = sum(d7) / len(d7) if d7 else 0.0
    if mean7 > 0 and len(d7) > 1:
        var7 = sum((x - mean7) ** 2 for x in d7) / len(d7)
        cv7 = math.sqrt(var7) / mean7
    else:
        cv7 = 0.0
    if n >= 2:
        slope = _ols_slope(list(range(n)), [float(v) for v in daily])
        slope_rel = slope / max(sum(daily) / n, 1.0)
    else:
        slope_rel = 0.0
    if n >= 3:
        log_slope = _ols_slope(list(range(n)),
                               [math.log(v + 0.5) for v in daily])
    else:
        log_slope = 0.0
    gfac = math.exp(max(-0.35, min(0.35, log_slope)))
    mult = (gfac ** 30 - 1) / (gfac - 1) if gfac > 1.001 else 30.0
    xproj = (visits + rate3 * mult) / 100000.0
    favshare = favorites / max(visits, 1)
    youth = -max(1, dsr) if dsr >= 0 else -1
    min_last3 = min(daily[-3:]) if daily else 0
    return {"id": gid, "visits": visits, "first3": first3, "last3": last3,
            "first7": first7, "last7": last7, "last1": last1,
            "growth7": growth7, "growth3": growth3, "accel": accel,
            "need": need, "need7": need7, "rate3": rate3, "rate7": rate7,
            "proj3": proj3, "xproj": xproj, "log_slope": log_slope,
            "favshare": favshare, "session": session, "youth": youth,
            "slope_rel": slope_rel, "cv7": cv7, "min_last3": min_last3,
            "daily": daily}


def _flags(r):
    """FADED / ISOLATED per 6029 sec.3. Returns (faded, isolated)."""
    d = r["daily"]
    n = len(d)
    peak = max(d) if d else 0
    faded = False
    if n >= 4 and d:
        d2 = list(d)
        d2.remove(peak)
        med = statistics.median(d2) if d2 else 0
        faded = peak > 3 * max(med, 1) and sum(d[-3:]) < 0.5 * peak
    isolated = False
    if d:
        pk = d.index(peak)
        neigh = []
        if pk > 0:
            neigh.append(d[pk - 1])
        if pk + 1 < n:
            neigh.append(d[pk + 1])
        if neigh:
            isolated = peak > 2.0 * max(statistics.median(neigh), 1)
    return faded, isolated


def build_case(data, cid):
    """Returns (X, y, ids, week_type) with LAB features, or None if the
    case is invalid (a game missing a functional field)."""
    snap = data[cid]["snap"]
    games = snap.get("games") or []
    raws = []
    for g in games:
        r = _game_raw(g)
        if r is None:
            return None
        raws.append(r)
    tot_l3 = sum(r["last3"] for r in raws)
    tot_l7 = sum(r["last7"] for r in raws)
    for r in raws:
        r["share3"] = r["last3"] / tot_l3 if tot_l3 else 0.0
        r["share7"] = r["last7"] / tot_l7 if tot_l7 else 0.0
    # platform signals, 6029 sec.4, over ALL games
    if raws:
        mean_f3 = sum(r["first3"] for r in raws) / len(raws)
        mean_l3 = sum(r["last3"] for r in raws) / len(raws)
        sum_f3 = sum(r["first3"] for r in raws)
        sum_l3 = sum(r["last3"] for r in raws)
        g3 = 0.0 if (sum_f3 == 0 and sum_l3 == 0) else mean_l3 / max(mean_f3, 1.0)
        sum_f7 = sum(r["first7"] for r in raws)
        sum_l7 = sum(r["last7"] for r in raws)
        g77 = 0.0 if sum_f7 == 0 else (sum_l7 - sum_f7) / sum_f7
    else:
        g3, g77 = 0.0, 0.0
    if g3 < 1.08 and g77 < 0.07:
        week = "dead"
    elif g3 < 1.28:
        week = "quiet"
    elif g3 < 1.48:
        week = "normal"
    else:
        week = "viral"
    bo = set(data[cid]["breakouts"])
    pool = []
    for r in raws:
        if r["visits"] >= ELIGIBLE:
            continue
        faded, isolated = _flags(r)
        if faded:
            continue
        r = dict(r)
        r["isolated"] = isolated
        r["is_new"] = (r["first3"] == 0)
        pool.append(r)
    n = len(pool)
    X = np.zeros((n, len(FEATURES)))
    for j, name in enumerate(FEATURES):
        vals = np.array([r[name] for r in pool], dtype=float)
        order = np.argsort(vals, kind="stable")
        ranks = np.empty(n, dtype=float)
        i = 0
        sv = vals[order]
        while i < n:
            k = i
            while k + 1 < n and sv[k + 1] == sv[i]:
                k += 1
            # 1-based average rank
            ranks[order[i:k + 1]] = (i + 1 + k + 1) / 2.0
            i = k + 1
        X[:, j] = ranks / max(n, 1)
    y = np.array([1.0 if r["id"] in bo else 0.0 for r in pool])
    ids = [r["id"] for r in pool]
    extra = [(r["is_new"], r["isolated"]) for r in pool]
    return X, y, ids, week, extra


def rank_with_weights(data, cid, w):
    """Rank one case with weight vector w (19 coefs + is_new + isolated
    + bias as the LAST element, matching the published order)."""
    built = build_case(data, cid)
    if built is None:
        return []
    X, y, ids, week, extra = built
    if week == "dead" or len(ids) == 0:
        return []
    k = {"quiet": 6, "normal": 6, "viral": 10}[week]
    coef = np.array(w[:19])
    z = X @ coef + w[21]  # bias is element 21
    for i, (is_new, isolated) in enumerate(extra):
        if is_new:
            z[i] += w[19]
        if isolated:
            z[i] += w[20]
    p = 1.0 / (1.0 + np.exp(-z))
    order = sorted(range(len(ids)), key=lambda i: (-p[i], ids[i]))
    return [ids[i] for i in order[:k]]


def train_lab(X, y, lam=0.2):
    n, d = X.shape
    Xb = np.column_stack([X, np.ones(n)])
    # NOTE: is_new / isolated enter as extra columns; caller stacks them.
    def nll(w):
        z = Xb @ w
        ll = np.sum(y * z - np.logaddexp(0.0, z))
        return -ll + lam * float(w[:-1] @ w[:-1])

    def grad(w):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xb.T @ (p - y)
        g[:-1] += 2 * lam * w[:-1]
        return g

    res = minimize(nll, np.zeros(d + 1), jac=grad, method="L-BFGS-B",
                   options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-8})
    return res.x


def design_matrix(data, cid):
    """Full design matrix for one case: 19 pct features + is_new +
    isolated, plus bias handled by train_lab's intercept column.
    Returns (X19+2, y, ids)."""
    built = build_case(data, cid)
    if built is None:
        return None
    X, y, ids, week, extra = built
    Xn = np.column_stack([X,
                          np.array([1.0 if e[0] else 0.0 for e in extra]),
                          np.array([1.0 if e[1] else 0.0 for e in extra])])
    return Xn, y, ids


def fit_lab_weights(data, cases):
    Xs, ys = [], []
    for cid in cases:
        dm = design_matrix(data, cid)
        if dm is None:
            continue
        Xs.append(dm[0])
        ys.append(dm[1])
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    w = train_lab(X, y)
    # w layout: 19 feats + is_new + isolated + intercept(bias)
    return w


def main():
    data = load_all()
    w_pub = COEF + [COEF_IS_NEW, COEF_ISOLATED, BIAS]
    print("=== STEP 1: published weights -> fit table ===")
    per_fit = {}
    for cid in CASES:
        picks = rank_with_weights(data, cid, w_pub)
        per_fit[cid] = round(score_picks(picks, data[cid]["breakouts"]), 4)
    print("fit :", json.dumps(per_fit))
    print("lab :", json.dumps(LAB_FIT))
    diffs = {c: round(per_fit[c] - LAB_FIT[c], 4) for c in CASES
             if abs(per_fit[c] - LAB_FIT[c]) > 1e-9}
    print("diffs (mine - lab):", json.dumps(diffs) if diffs else "NONE — EXACT MATCH")
    mean12 = round(sum(per_fit[c] for c in
                       ["p%02d" % i for i in range(1, 13)]) / 12, 4)
    print("mean12:", mean12, "(lab 0.5696)")

    print("=== STEP 2: 9-fold LOO, breakout-only stack, refit weights ===")
    per_loo = {}
    for cid in BREAKOUT_CASES:
        tr = [c for c in BREAKOUT_CASES if c != cid]
        w = fit_lab_weights(data, tr)
        picks = rank_with_weights(data, cid, w)
        per_loo[cid] = round(score_picks(picks, data[cid]["breakouts"]), 4)
    print("loo :", json.dumps(per_loo))
    print("lab :", json.dumps(LAB_LOO))
    mean9 = round(sum(per_loo.values()) / 9, 4)
    print("mean9:", mean9, "(lab 0.4283)")
    print("diffs (mine - lab):",
          json.dumps({c: round(per_loo[c] - LAB_LOO[c], 4) for c in BREAKOUT_CASES}))


if __name__ == "__main__":
    main()
