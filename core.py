#!/usr/bin/env python3
"""Lane 1 ceiling round — shared core: data loading, exact scorer,
parameterized v23-style ranker with extra legal features.

The in-process scorer implements the OFFICIAL checker formula exactly
(see checker pack/main.ts header): pick at rank i earns 1/log2(i+1)
when breakout; denominator sums 1/log2(i+1) over
i = 1..max(|L|, min(|T|, 10)). Empty list scores 1 iff T empty else 0.
T = reference 'breakouts' else 'ranked'. Verified against the real
checker on v23 picks (see verify_scorer.py output in SESSION notes).
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(
    ROOT, "kit-fresh",
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit")
CASES = ["ex1"] + ["p%02d" % i for i in range(1, 13)]
BARS = {"ex1": 1.0}
BARS.update({("p%02d" % i): 0.4 for i in range(1, 13)})
BREAKOUT_CASES = ["p%02d" % i for i in range(1, 10)]  # p01-p09
NONE_CASES = ["p10", "p11", "p12"]
ELIGIBLE = 25000
BREAKOUT_VISITS = 100000


def load_all():
    data = {}
    for cid in CASES:
        snap = json.load(open(os.path.join(KIT, "examples", "input", cid + ".in")))
        ref = json.load(open(os.path.join(KIT, "examples", "reference", cid + ".out")))
        t = ref.get("breakouts") or ref.get("ranked") or []
        data[cid] = {"snap": snap, "ref": ref, "breakouts": list(t),
                     "bar": BARS[cid]}
    return data


def score_picks(picks, breakouts):
    """Exact official score. picks: ordered list of ids."""
    t = set(breakouts)
    if not t:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    num = sum(1.0 / math.log2(i + 2) for i, p in enumerate(picks) if p in t)
    n = max(len(picks), min(len(t), 10))
    den = sum(1.0 / math.log2(i + 2) for i in range(n))
    return num / den


def med(vals):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return 0.0
    if n % 2:
        return float(v[n // 2])
    return (v[n // 2 - 1] + v[n // 2]) / 2.0


def signals(g):
    """Per-game legal features (no name/creator/id/date)."""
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
    mid3 = sum(daily[5:8]) if n >= 8 else sum(daily[3:6]) if n >= 6 else 0
    # windows: first half / second half (relative to series length)
    h = n // 2
    first_half = sum(daily[:h]) if h else 0
    second_half = sum(daily[h:]) if h else 0
    growth = l3 / max(f3, 1)
    g77 = l7 / max(f7, 1)
    # acceleration: last3 vs middle-3 (days 6-8), and second half vs first
    accel = l3 / max(mid3, 1)
    half_growth = second_half / max(first_half, 1)
    # late slope: mean of last 3 days vs mean of days 8-10
    late = sum(daily[-3:]) / 3.0
    mid = sum(daily[7:10]) / 3.0 if n >= 10 else sum(daily[4:7]) / 3.0
    slope = late / max(mid, 1)
    # consistency of the last 7 days: 1 - cv (1 = perfectly flat)
    last7 = daily[-7:] if n >= 7 else daily
    m7 = sum(last7) / max(len(last7), 1)
    var7 = sum((x - m7) ** 2 for x in last7) / max(len(last7), 1)
    cv7 = math.sqrt(var7) / max(m7, 1)
    # monotonicity of last 3 days (rising into snapshot end)
    last3_list = daily[-3:] if n >= 3 else daily
    rising = 1.0 if len(last3_list) >= 2 and last3_list[-1] >= last3_list[-2] >= last3_list[0] else 0.0
    # need: projected 30-day visits from recent level over gap to 100k
    need = (l3 / 3.0 * 30.0) / max(BREAKOUT_VISITS - visits, 1)
    need7 = (l7 / 7.0 * 30.0) / max(BREAKOUT_VISITS - visits, 1)
    # peak position: day index of max (late peak = still rising)
    pk = max(range(n), key=lambda i: daily[i]) if daily else 0
    peak_pos = pk / max(n - 1, 1)
    # spike trap (classic faded spike)
    trap = False
    if n >= 4 and daily:
        peak = max(daily)
        rest = list(daily)
        rest.remove(peak)
        if peak > 3.0 * max(med(rest), 1) and l3 < 0.5 * peak:
            trap = True
    # isolated peak ratio (peak vs median of neighbours)
    peak_iso = 1.0
    if daily:
        neigh = []
        if pk > 0:
            neigh.append(daily[pk - 1])
        if pk < n - 1:
            neigh.append(daily[pk + 1])
        if neigh:
            peak_iso = daily[pk] / max(med(neigh), 1)
    # level: recent daily level (log) — absolute size of the recent flow
    log_l3 = math.log10(max(l3, 1))
    return {"id": str(g.get("id")), "visits": visits, "f3": f3,
            "growth": growth, "g77": g77, "need": need, "need7": need7,
            "l3": float(l3), "fav": fav / max(visits, 1),
            "sess": sess, "days": days, "trap": trap,
            "peak_iso": peak_iso, "days_neg": -float(days),
            "accel": accel, "half_growth": half_growth, "slope": slope,
            "cv7": cv7, "consist": 1.0 - min(cv7, 1.0),
            "rising": rising, "log_l3": log_l3, "peak_pos": peak_pos,
            "l7": float(l7), "daily": daily}


def platform(games):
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


def track_pct(group, weights):
    """Percentile (0=best) of each game under rank-sum within its track."""
    rs = {r["id"]: 0.0 for r in group}
    for col, w in weights.items():
        order = sorted(group, key=lambda r: (-r[col], r["id"]))
        for pos, r in enumerate(order):
            rs[r["id"]] += w * pos
    order = sorted(group, key=lambda r: (rs[r["id"]], r["id"]))
    denom = max(len(group) - 1, 1)
    return {r["id"]: i / denom for i, r in enumerate(order)}


# ---- default v23 parameters ----
V23 = {
    "gate_g3": 1.08, "gate_g77": 0.07,
    "k_quiet": 6, "k_normal": 8, "k_viral": 10,
    "q_g3": 1.28, "n_g3": 1.48,
    "new_w": {"need": 2, "l3": 1, "fav": 2, "sess": 2},
    "mat_w": {"g77": 2, "need": 2, "fav": 1, "sess": 1, "days_neg": 1},
    "peak_thr": 2.0, "peak_pen": 0.25,
    "use_trap": True, "trap_factor": 3.0, "trap_fade": 0.5,
    "use_peak": True,
}


def rank_snapshot(snap, p=None):
    """Parameterised v23-style ranker. p overrides V23 keys."""
    q = dict(V23)
    if p:
        q.update(p)
    games = snap.get("games") or []
    g3, g77 = platform(games)
    if q["gate_g3"] is not None and g3 < q["gate_g3"] and g77 < q["gate_g77"]:
        return []
    if g3 < q["q_g3"]:
        k = q["k_quiet"]
    elif g3 < q["n_g3"]:
        k = q["k_normal"]
    else:
        k = q["k_viral"]
    rows = []
    for g in games:
        try:
            visits = int(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE:
            continue
        s = signals(g)
        if q["use_trap"] and s["trap"]:
            continue
        rows.append(s)
    if not rows:
        return []
    new = [r for r in rows if r["f3"] == 0]
    mat = [r for r in rows if r["f3"] > 0]
    pct = {}
    if new:
        pct.update(track_pct(new, q["new_w"]))
    if mat:
        pct.update(track_pct(mat, q["mat_w"]))
    if q["use_peak"]:
        for r in rows:
            if r["peak_iso"] > q["peak_thr"]:
                pct[r["id"]] = min(1.0, pct[r["id"]] + q["peak_pen"])
    ordered = sorted(rows, key=lambda r: (pct[r["id"]], r["id"]))
    return [r["id"] for r in ordered[:k]]


def evaluate(data, p=None, cases=None):
    """Evaluate params on cases. Returns dict with per-case scores."""
    cases = cases or CASES
    per = {}
    for cid in cases:
        d = data[cid]
        picks = rank_snapshot(d["snap"], p)
        per[cid] = {"score": score_picks(picks, d["breakouts"]),
                    "picks": picks,
                    "pass": score_picks(picks, d["breakouts"]) >= d["bar"] - 1e-9}
    return per


def summarize(per):
    """Aggregate: mean p01-p12, passes, bar counts over 9 breakout cases,
    none 3/3, ex1."""
    scores12 = [per[c]["score"] for c in BREAKOUT_CASES + NONE_CASES]
    mean12 = sum(scores12) / 12.0
    passes = sum(1 for c in BREAKOUT_CASES + NONE_CASES if per[c]["pass"])
    bars = {}
    for bar in (0.2, 0.4, 0.6):
        bars[bar] = sum(1 for c in BREAKOUT_CASES if per[c]["score"] >= bar - 1e-9)
    none_ok = sum(1 for c in NONE_CASES if per[c]["score"] >= 1.0 - 1e-9)
    quiet = [per[c]["score"] for c in ("p01", "p02", "p03")]
    normal = [per[c]["score"] for c in ("p04", "p05", "p06")]
    viral = [per[c]["score"] for c in ("p07", "p08", "p09")]
    return {"mean12": round(mean12, 4),
            "passes12": passes,
            "bars_breakout": bars,
            "bars_total": {b: bars[b] + 3 for b in bars},  # + none weeks (1.0)
            "none": none_ok,
            "ex1": per["ex1"]["score"],
            "quiet_mean": round(sum(quiet) / 3, 4),
            "normal_mean": round(sum(normal) / 3, 4),
            "viral_mean": round(sum(viral) / 3, 4),
            "per_case": {c: round(per[c]["score"], 4) for c in
                         ["p%02d" % i for i in range(1, 13)]}}
