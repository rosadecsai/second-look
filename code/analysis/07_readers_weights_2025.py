"""Readers' weights and allowed values among the accepted papers of 2025, within each
presentation category (poster, spotlight, oral).

Writes output/paper_numbers_cit_final_e.json.

This is the analysis code as it was run on 20 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import os, pickle, json
import numpy as np, pandas as pd
C = OUT
J = load("openalex_final_join.pkl"); t5 = J["t5"].copy(); RL = load("rev_long.pkl")
dims = ["soundness", "contribution", "presentation"]; r = RL[2025].dropna(subset=["rating0", "rating1"]); g = r.groupby("id"); K = pd.DataFrame({s_: g[s_ + "0"].mean() for s_ in dims}); t = t5.join(K, on="id"); A = t[t.status != "Reject"].dropna(subset=dims + ["m0", "d", "oa"]).reset_index(drop=True)
print("accepted 2025:", len(A), "| by category:", A.status.value_counts().to_dict())
def one(s, within):
    v = {c: s[c].values.astype(float) for c in dims + ["m0", "d", "oa"]}
    if within:
        gi = pd.factorize(s.status)[0]; cnt = np.bincount(gi).astype(float)
        for c in v: v[c] = v[c] - (np.bincount(gi, weights=v[c]) / cnt)[gi]
    X = np.column_stack([np.ones(len(s))] + [v[x] for x in dims]); a = np.linalg.lstsq(X, v["m0"], rcond=None)[0][1:]; cov0 = np.array([np.cov(v[x], v["m0"])[0, 1] for x in dims]); om = a * cov0 / (a @ cov0)
    bb = np.linalg.lstsq(X, v["oa"], rcond=None)[0][1:]; rho = bb / a; tt = rho / (om @ rho); S = -np.cov(v["m0"], v["d"])[0, 1]; V0 = v["m0"].var(ddof=1); VD = v["d"].var(ddof=1)
    lam_t = (S * (V0 - S) + tt * V0 * (VD - S)) / (VD * (V0 - S) + tt * S * (VD - S)); Z = np.column_stack([np.ones(len(s)), v["m0"], v["d"]]); c = np.linalg.lstsq(Z, v["oa"], rcond=None)[0]
    return np.concatenate([a, om, tt, lam_t, [c[2] / c[1], S, V0, VD, om @ rho]])
out = {}
for within in (False, True):
    pt = one(A, within); rng = np.random.default_rng(21); bs = np.array([one(A.iloc[rng.integers(0, len(A), len(A))], within) for _ in range(800)]); q = lambda k: [round(float(pt[k]), 3)] + [round(float(x), 3) for x in np.percentile(bs[:, k], [2.5, 97.5])]
    res = {"n": len(A), "panel_weight": [round(float(x), 3) for x in pt[0:3]], "share_first_look": [round(float(x), 3) for x in pt[3:6]], "relative_weight": {d_: q(6 + k) for k, d_ in enumerate(dims)}, "value_if_only": {d_: q(9 + k) for k, d_ in enumerate(dims)}, "observed_value": q(12), "S": round(float(pt[13]), 4), "V0": round(float(pt[14]), 3), "VD": round(float(pt[15]), 3), "denominator_sum_omega_rho": q(16),
           "share_draws_observed_below_soundness_only": round(float((bs[:, 12] < bs[:, 9]).mean()), 3), "observed_minus_soundness_only": [round(float(pt[12] - pt[9]), 3)] + [round(float(x), 3) for x in np.percentile(bs[:, 12] - bs[:, 9], [2.5, 97.5])]}
    out["within_category" if within else "all_accepted_together"] = res; print("within category" if within else "all accepted together", "->", json.dumps(res))
json.dump(out, open(os.path.join(C, "paper_numbers_cit_final_e.json"), "w"), indent=1)
