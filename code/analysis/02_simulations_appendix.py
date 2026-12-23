"""Simulations of Supplementary Section S3: talk without news when influence depends on the level of the
ratings, and a chair with private information that also predicts the yardstick.

Writes output/paper_sims_v11.json.

This is the analysis code as it was run on 19 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import numpy as np, pandas as pd, json, os
rng = np.random.default_rng(20261219); SIM = {}
def ols(X, y): return np.linalg.lstsq(np.column_stack([np.ones(len(y))] + list(X)), y, rcond=None)[0][1:]
def fe_coef(y, d, g):
    g = pd.factorize(g)[0]; ng = g.max() + 1; cnt = np.bincount(g, minlength=ng); dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]; Y, D = dm(y), dm(d); return float((D @ Y) / (D @ D))
# ---- A. talk without news, with influence that depends on the level of the ratings
n = 1_000_000; k = 4; T = rng.normal(5.2, 1.0, n); B = rng.normal(0, 0.5, n)
for label, e in (("normal errors", rng.normal(0, 1.2, (n, k))), ("heavy-tailed errors", rng.standard_t(3, (n, k)) * 0.7)):
    R0 = np.clip(np.rint(T[:, None] + B[:, None] + e), 1, 10); med = np.median(R0, axis=1); low = R0.argmin(axis=1); move = (med >= 5) & (rng.random(n) < 0.8)
    R1 = R0.copy(); idx = np.flatnonzero(move); R1[idx, low[idx]] = R0[idx, low[idx]] + 0.8 * (med[idx] - R0[idx, low[idx]])
    M0, M1 = R0.mean(1), R1.mean(1); D = M1 - M0; Y = T + rng.normal(0, 2.0, n); Yb = (T + rng.normal(0, 1.5, n) > 6.3).astype(float)
    S0 = np.sort(R0, axis=1).astype(int); key = S0[:, 0] * 1000 + S0[:, 1] * 100 + S0[:, 2] * 10 + S0[:, 3] - 1111 + (S0 == 10).sum(1) * 100000
    key = pd.factorize([tuple(r) for r in S0[:200000]])[0] if False else (S0 @ np.array([11 ** 3, 11 ** 2, 11, 1]))
    out = {"share_revised": float((D != 0).mean()), "corr_M0_D": float(np.corrcoef(M0, D)[0, 1]), "lambda_star": float(-np.cov(M0, D)[0, 1] / D.var())}
    for nm, yv in (("linear", Y), ("binary", Yb)):
        b = ols([M0, D], yv); out[nm] = {"corr_Y_D": float(np.corrcoef(yv, D)[0, 1]), "first_look_point": float(b[0]), "revised_point": float(b[1]), "lambda": float(b[1] / b[0]), "revised_point_given_all_first_ratings": fe_coef(yv, D, key)}
    SIM["talk_" + label.split()[0]] = out; print(label, json.dumps({a: (round(v, 3) if not isinstance(v, dict) else {c: round(w, 3) for c, w in v.items()}) for a, v in out.items()}))
# ---- B. a chair with private information that also predicts the yardstick
n = 2_000_000; M0 = rng.normal(5.2, 1.06, n); u = rng.random(n); pr = 1 / (1 + np.exp(-(M0 - 5.2) * 0.45)); up = u < 0.78 * pr; dn = (~up) & (u > 0.96)
D = np.where(up, rng.gamma(1.6, 0.42, n), np.where(dn, -rng.gamma(1.5, 0.3, n), 0.0)); M1 = M0 + D
print("\nchair simulation: share with a raise", round(float(up.mean()), 3), "| a cut", round(float(dn.mean()), 3), "| corr(M0, D)", round(float(np.corrcoef(M0, D)[0, 1]), 3), "| sd of D", round(float(D.std()), 3))
rows = []
for lam in (1.0, 0.5):
    for rho in (0.0, 0.2, 0.4):
        eps = rng.normal(0, 1.0, n); Y = 0.35 * (M0 + lam * D) + eps; s = 0.55 * (rho * eps + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n)); idx = M1 + s; acc = idx >= np.quantile(idx, 0.61)
        agree = float((acc == (M1 >= np.quantile(M1, 0.61))).mean()); b_all = ols([M0, D], Y); g = acc.astype(int)
        dmn = lambda x: x - (np.bincount(g, weights=x) / np.bincount(g))[g]; bw = np.linalg.lstsq(np.column_stack([dmn(M0), dmn(D)]), dmn(Y), rcond=None)[0]; br = ols([M0[~acc], D[~acc]], Y[~acc])
        bins = np.round(M1 / 0.25).astype(int); theta_bin = fe_coef(Y, D, bins * 2 + g); pacc = pd.Series(acc.astype(float)).groupby(bins).transform("mean").values; far = (~acc) & (pacc < 0.05); bf = ols([M0[far], D[far]], Y[far])
        rows.append({"true_value": lam, "link": rho, "decisions_agree_with_scores": round(agree, 3), "all_papers": round(float(b_all[1] / b_all[0]), 3), "within_decision": round(float(bw[1] / bw[0]), 3), "rejected_only": round(float(br[1] / br[0]), 3),
                     "equal_final_score_difference": round(theta_bin, 4), "true_difference": round(0.35 * (lam - 1), 4), "far_below_bar": round(float(bf[1] / bf[0]), 3), "share_far": round(float(far.mean()), 3)})
SIM["chair"] = rows; print(pd.DataFrame(rows).to_string(index=False))
json.dump(SIM, open(os.path.join(OUT, "paper_sims_v11.json"), "w"), indent=1)
