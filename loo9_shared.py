#!/usr/bin/env python3
"""Shared-protocol LOO (lab definition, seq 6027): 9 folds, one breakout
case held out per fold (p01-p09); training stack = the other 8 breakout
cases ONLY (dead weeks p10-p12 never in the stack, never folds).
Features are within-case percentiles computed once (same data object);
only the logistic weights are refit per fold (L-BFGS-B, lambda 0.2).
Everything else identical to the lane-1 runs (dead gate, spike drop,
lengths 6/6/10 for C4-repro; B1 blend alpha fixed 0.25, per-track
weights refit per fold).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import BREAKOUT_CASES, load_all, score_picks
from logit import fit_all, rank_case_logit
from learned2 import fit_per_track
from final_push import rank_blend

data = load_all()

# --- C4-repro under the shared protocol ---
per_c4 = {}
for cid in BREAKOUT_CASES:
    tr = [c for c in BREAKOUT_CASES if c != cid]
    w = fit_all(data, lam=0.2, cases=tr)
    picks = rank_case_logit(data, cid, w)
    per_c4[cid] = round(score_picks(picks, data[cid]["breakouts"]), 4)
mean9_c4 = round(sum(per_c4.values()) / 9, 4)
print("C4-repro LOO 9-fold (breakout-only stack):", json.dumps(per_c4))
print("C4-repro LOO mean9:", mean9_c4)
print("Lab C4 LOO per fold: p01 0.1171, p02 0.1303, p03 0.3026, p04 0.2987,"
      " p05 0.4539, p06 0.6837, p07 0.5430, p08 0.7632, p09 0.5622, mean9 0.4283")

# --- B1 a=0.25 under the shared protocol ---
per_b1 = {}
for cid in BREAKOUT_CASES:
    tr = [c for c in BREAKOUT_CASES if c != cid]
    wn, wm = fit_per_track(data, cases=tr)
    picks = rank_blend(data, cid, wn, wm, 0.25)
    per_b1[cid] = round(score_picks(picks, data[cid]["breakouts"]), 4)
mean9_b1 = round(sum(per_b1.values()) / 9, 4)
print("B1 a=0.25 LOO 9-fold (breakout-only stack):", json.dumps(per_b1))
print("B1 a=0.25 LOO mean9:", mean9_b1)
print("B1 a=0.25 LOO 12-fold (lane protocol, REPORT.md): mean9 0.4008,"
      " per fold p01 0.1303, p02 0, p03 0.4104, p04 0.2591, p05 0.4539,"
      " p06 0.3933, p07 0.6023, p08 0.6809, p09 0.6773")
