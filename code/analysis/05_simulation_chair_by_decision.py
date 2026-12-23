"""Simulation of a chair with private information, estimated within decision categories
(Supplementary Section S3, Table S2).  Reads output/paper_sims_v11.json (script 02).

Writes output/paper_sims_v13.json.

This is the analysis code as it was run on 20 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import numpy as np, pandas as pd, json, os
rng = np.random.default_rng(20261219)                      # same generator and same order of draws as the simulation of version 1.1
def ols(X, y): return np.linalg.lstsq(np.column_stack([np.ones(len(y))] + list(X)), y, rcond=None)[0][1:]
def fe_coef(y, d, g):
    g = pd.factorize(g)[0]; ng = g.max() + 1; cnt = np.bincount(g, minlength=ng); dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]; Y, D = dm(y), dm(d); return float((D @ Y) / (D @ D))
# part A of that simulation only advances the generator here (its results are already saved)
n = 1_000_000; k = 4; _ = rng.normal(5.2, 1.0, n); _ = rng.normal(0, 0.5, n); _ = rng.normal(0, 1.2, (n, k)); _ = rng.standard_t(3, (n, k))
for _i in range(2): _ = rng.random(n); _ = rng.normal(0, 2.0, n); _ = rng.normal(0, 1.5, n)
# ---- B. a chair with private information that also predicts the yardstick
n = 2_000_000; M0 = rng.normal(5.2, 1.06, n); u = rng.random(n); pr = 1 / (1 + np.exp(-(M0 - 5.2) * 0.45)); up = u < 0.78 * pr; dn = (~up) & (u > 0.96)
D = np.where(up, rng.gamma(1.6, 0.42, n), np.where(dn, -rng.gamma(1.5, 0.3, n), 0.0)); M1 = M0 + D
rows = []
def scenario(lam, rho):
    eps = rng.normal(0, 1.0, n); Y = 0.35 * (M0 + lam * D) + eps; s = 0.55 * (rho * eps + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n)); idx = M1 + s; acc = idx >= np.quantile(idx, 0.61)
    agree = float((acc == (M1 >= np.quantile(M1, 0.61))).mean()); g = acc.astype(int)
    dmn = lambda x: x - (np.bincount(g, weights=x) / np.bincount(g))[g]; bw = np.linalg.lstsq(np.column_stack([dmn(M0), dmn(D)]), dmn(Y), rcond=None)[0]; br = ols([M0[~acc], D[~acc]], Y[~acc]); ba = ols([M0[acc], D[acc]], Y[acc])
    bins = np.round(M1 / 0.25).astype(int); pacc = pd.Series(acc.astype(float)).groupby(bins).transform("mean").values; far = (~acc) & (pacc < 0.05); safe = acc & (pacc >= 0.95); bf = ols([M0[far], D[far]], Y[far]); bs = ols([M0[safe], D[safe]], Y[safe])
    return {"true_value": lam, "link": rho, "decisions_agree_with_scores": round(agree, 3), "within_decision": round(float(bw[1] / bw[0]), 3), "rejected_only": round(float(br[1] / br[0]), 3), "accepted_only": round(float(ba[1] / ba[0]), 3),
            "accepted_first_look_point": round(float(ba[0]), 3), "accepted_revised_point": round(float(ba[1]), 3), "rejected_first_look_point": round(float(br[0]), 3), "rejected_revised_point": round(float(br[1]), 3),
            "far_below_bar": round(float(bf[1] / bf[0]), 3), "far_above_bar": round(float(bs[1] / bs[0]), 3), "far_above_first_look_point": round(float(bs[0]), 3), "far_above_revised_point": round(float(bs[1]), 3), "share_far_above_of_accepted": round(float(safe.sum() / acc.sum()), 3),
            "equal_final_accepted": round(fe_coef(Y[acc], D[acc], bins[acc]), 4), "equal_final_rejected": round(fe_coef(Y[~acc], D[~acc], bins[~acc]), 4), "true_difference": round(0.35 * (lam - 1), 4)}
for lam in (1.0, 0.5):
    for rho in (0.0, 0.2, 0.4): rows.append(scenario(lam, rho))
old = json.load(open(os.path.join(OUT, "paper_sims_v11.json")))["chair"]
print("same draws as before:", all(abs(a["within_decision"] - b["within_decision"]) < 1e-9 and abs(a["rejected_only"] - b["rejected_only"]) < 1e-9 and abs(a["far_below_bar"] - b["far_below_bar"]) < 1e-9 for a, b in zip(rows, old)))
for rho in (0.0, 0.2, 0.4): rows.append(scenario(0.0, rho))                # a further case: a revised point worth nothing
T = pd.DataFrame(rows); pd.set_option("display.width", 250); print(T.to_string(index=False))
json.dump({"chair_by_decision": rows}, open(os.path.join(OUT, "paper_sims_v13.json"), "w"), indent=1)
