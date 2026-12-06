#!/usr/bin/env python3
"""Undervisited Radar candidate — lane 1 ceiling round, blend B1 (a=0.25).

Design: per-track L2 logistic ranker (NEW f3==0 / MATURE f3>0), each
trained on the 12 public practice snapshots, blended 25/75 with the
v23 rank-sum percentile. Dead gate, spike-trap drop, list lengths
6/6/10 and the isolated-peak penalty are the v23 design.

Stdlib only, deterministic, offline. Reads MAKEFUN_INPUT_DIR/*.in,
writes MAKEFUN_OUTPUT_DIR/<id>.out as {"ranked": [...]}.
No name/creator/id/date features are used anywhere.

Weights below are the fitted logistic coefficients (lambda=0.2,
sum-loss L2) trained on the 12 public practice cases only.
Feature order (19 pooled midrank percentiles, high = better):
growth, g77, need, need7, l3, last1, late_mom, fav, sess, days_neg,
accel, half_growth, slope, consist, peak_pos, rising, log_l3,
visits_neg, peak_iso_neg; then is_new, peak_flag, intercept.
"""

import json
import math
import os
import sys

ELIGIBLE = 25000
BREAKOUT_VISITS = 100000
GATE_G3 = 1.08
GATE_G77 = 0.07
Q_G3 = 1.28
N_G3 = 1.48
K_QUIET = 6
K_NORMAL = 6
K_VIRAL = 10
ALPHA = 0.25  # weight of the logistic percentile in the blend
PEAK_THR = 2.0
PEAK_PEN = 0.25

# v23 rank-sum weights (percentile merge baseline).
NEW_W = {"need": 2, "l3": 1, "fav": 2, "sess": 2}
MAT_W = {"g77": 2, "need": 2, "fav": 1, "sess": 1, "days_neg": 1}

# Fitted per-track logistic weights (see docstring for feature order).
W_NEW = [0.343201, -0.539438, 0.660999, 0.153271, 0.722889, 1.403999,
         0.012595, 1.275508, 1.637281, 0.184793, 0.273714, -0.539438,
         1.72965, 0.847628, -0.099642, 1.911987, 0.722889, 0.559128,
         -1.252354, 0.000014, -0.828189, -9.286138]
W_MAT = [0.787091, 1.067717, 1.522643, 1.378513, 1.418134, 1.553432,
         1.550412, 1.606845, 1.022217, -0.174871, -0.1129, 1.067717,
         0.836844, -2.142416, -1.023112, -0.736329, 1.418134, 0.677482,
         0.428606, 0.0, -3.667116, -10.776121]
FEAT_NAMES = ["growth", "g77", "need", "need7", "l3", "last1", "late_mom",
              "fav", "sess", "days_neg", "accel", "half_growth", "slope",
              "consist", "peak_pos", "rising", "log_l3", "visits_neg",
              "peak_iso_neg"]


def _med(vals):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return 0.0
    if n % 2:
        return float(v[n // 2])
    return (v[n // 2 - 1] + v[n // 2]) / 2.0


def _signals(g):
    daily = [max(0, int(x)) for x in (g.get("daily_visits") or [])]
    visits = max(0, int(g.get("visits") or 0))
    fav = max(0, int(g.get("favorites") or 0))
    sess = float(g.get("avg_session_min") or 0.0)
    days = max(1, int(g.get("days_since_release") or 1))
    n = len(daily)
    f3 = sum(daily[:3])
    l3 = sum(daily[-3:]) if daily else 0
    f7 = sum(daily[:7])
    l7 = sum(daily[-7:]) if daily else 0
    mid3 = sum(daily[5:8]) if n >= 8 else (sum(daily[3:6]) if n >= 6 else 0)
    h = n // 2
    first_half = sum(daily[:h]) if h else 0
    second_half = sum(daily[h:]) if h else 0
    growth = l3 / max(f3, 1)
    g77 = l7 / max(f7, 1)
    accel = l3 / max(mid3, 1)
    half_growth = second_half / max(first_half, 1)
    late = sum(daily[-3:]) / 3.0
    mid = sum(daily[7:10]) / 3.0 if n >= 10 else sum(daily[4:7]) / 3.0
    slope = late / max(mid, 1)
    last7 = daily[-7:] if n >= 7 else daily
    m7 = sum(last7) / max(len(last7), 1)
    var7 = sum((x - m7) ** 2 for x in last7) / max(len(last7), 1)
    cv7 = math.sqrt(var7) / max(m7, 1)
    last3_list = daily[-3:] if n >= 3 else daily
    rising = 1.0 if (len(last3_list) >= 2
                     and last3_list[-1] >= last3_list[-2] >= last3_list[0]) \
        else 0.0
    need = (l3 / 3.0 * 30.0) / max(BREAKOUT_VISITS - visits, 1)
    need7 = (l7 / 7.0 * 30.0) / max(BREAKOUT_VISITS - visits, 1)
    pk = max(range(n), key=lambda i: daily[i]) if daily else 0
    peak_pos = pk / max(n - 1, 1)
    trap = False
    if n >= 4 and daily:
        peak = max(daily)
        rest = list(daily)
        rest.remove(peak)
        if peak > 3.0 * max(_med(rest), 1) and l3 < 0.5 * peak:
            trap = True
    peak_iso = 1.0
    if daily:
        neigh = []
        if pk > 0:
            neigh.append(daily[pk - 1])
        if pk < n - 1:
            neigh.append(daily[pk + 1])
        if neigh:
            peak_iso = daily[pk] / max(_med(neigh), 1)
    last1 = daily[-1] if daily else 0
    rate3 = l3 / 3.0
    return {"id": str(g.get("id")), "visits": visits, "f3": f3,
            "growth": growth, "g77": g77, "need": need, "need7": need7,
            "l3": float(l3), "fav": fav / max(visits, 1),
            "sess": sess, "days": days, "trap": trap,
            "peak_iso": peak_iso, "days_neg": -float(days),
            "accel": accel, "half_growth": half_growth, "slope": slope,
            "consist": 1.0 - min(cv7, 1.0), "peak_pos": peak_pos,
            "rising": rising, "log_l3": math.log10(max(l3, 1)),
            "visits_neg": -math.log10(max(visits, 1)),
            "peak_iso_neg": -peak_iso, "last1": float(last1),
            "late_mom": last1 / max(rate3, 1.0)}


def _platform(games):
    n = 0
    for g in games:
        n = max(n, len(g.get("daily_visits") or []))
    if n == 0:
        return 1.0, 0.0
    tot = []
    for j in range(n):
        s = 0
        for g in games:
            d = g.get("daily_visits") or []
            if j < len(d):
                s += max(0, int(d[j]))
        tot.append(s)
    f3 = sum(tot[:3]) / 3.0
    l3 = sum(tot[-3:]) / 3.0
    g3 = l3 / max(f3, 1.0)
    if len(tot) >= 7:
        g77 = (sum(tot[-7:]) - sum(tot[:7])) / max(sum(tot[:7]), 1.0)
    else:
        g77 = 0.0
    return g3, g77


def _midrank_pct(rows):
    """Pooled midrank percentiles (0..1) for the 19 features."""
    n = len(rows)
    out = []
    for j, name in enumerate(FEAT_NAMES):
        vals = [r[name] for r in rows]
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            k = i
            while k + 1 < n and vals[order[k + 1]] == vals[order[i]]:
                k += 1
            for t in range(i, k + 1):
                ranks[order[t]] = (i + k) / 2.0
            i = k + 1
        out.append([r / max(n - 1, 1) for r in ranks])
    # out[j][i] -> transpose to per-row feature vectors
    return [[out[j][i] for j in range(len(FEAT_NAMES))] for i in range(n)]


def _track_pct(group, weights):
    rs = {r["id"]: 0.0 for r in group}
    for col, w in weights.items():
        order = sorted(group, key=lambda r: (-r[col], r["id"]))
        for pos, r in enumerate(order):
            rs[r["id"]] += w * pos
    order = sorted(group, key=lambda r: (rs[r["id"]], r["id"]))
    denom = max(len(group) - 1, 1)
    return {r["id"]: i / denom for i, r in enumerate(order)}


def rank_snapshot(snap):
    games = snap.get("games") or []
    g3, g77 = _platform(games)
    if g3 < GATE_G3 and g77 < GATE_G77:
        return []
    k = K_QUIET if g3 < Q_G3 else (K_NORMAL if g3 < N_G3 else K_VIRAL)
    rows = []
    for g in games:
        try:
            visits = int(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE:
            continue
        s = _signals(g)
        if s["trap"]:
            continue
        rows.append(s)
    if not rows:
        return []
    # pooled percentiles -> per-track logistic scores -> track pct
    feats = _midrank_pct(rows)
    t_pct = {}
    for track_rows, track_w, is_new_val in (
            ([r for r in rows if r["f3"] == 0], W_NEW, 1.0),
            ([r for r in rows if r["f3"] > 0], W_MAT, 0.0)):
        if not track_rows:
            continue
        idx = [i for i, r in enumerate(rows)
               if (r["f3"] == 0) == (is_new_val == 1.0)]
        scores = []
        for i in idx:
            x = feats[i] + [is_new_val,
                            1.0 if rows[i]["peak_iso"] > PEAK_THR else 0.0]
            w = track_w
            scores.append(sum(a * b for a, b in zip(x, w[:-1])) + w[-1])
        order = sorted(range(len(idx)),
                       key=lambda t: (-scores[t], rows[idx[t]]["id"]))
        denom = max(len(idx) - 1, 1)
        for pos, t in enumerate(order):
            t_pct[rows[idx[t]]["id"]] = pos / denom
    # v23 rank-sum percentiles + peak penalty
    new = [r for r in rows if r["f3"] == 0]
    mat = [r for r in rows if r["f3"] > 0]
    v_pct = {}
    if new:
        v_pct.update(_track_pct(new, NEW_W))
    if mat:
        v_pct.update(_track_pct(mat, MAT_W))
    for r in rows:
        if r["peak_iso"] > PEAK_THR:
            v_pct[r["id"]] = min(1.0, v_pct[r["id"]] + PEAK_PEN)
    blend = {r["id"]: (1 - ALPHA) * v_pct[r["id"]] + ALPHA * t_pct[r["id"]]
             for r in rows}
    ordered = sorted(rows, key=lambda r: (blend[r["id"]], r["id"]))
    return [r["id"] for r in ordered[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        cid = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                snap = json.load(fh)
            picks = rank_snapshot(snap)
        except Exception:
            picks = []
        try:
            with open(os.path.join(out_dir, cid + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}))
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
