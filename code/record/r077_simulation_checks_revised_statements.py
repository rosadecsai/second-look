# Record of the analysis, cell 77 of the notebook (2026-12-19 10:17 UTC+1).
# Simulation checks of the formal statements revised in the second version.
# Reads: -.  Writes: paper_checks_v11.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import numpy as np, pandas as pd, json, os
rng = np.random.default_rng(1912); n = 2_000_000; CHK = {}
def proj(y, m0, d):
    X = np.column_stack([np.ones(len(y)), m0, d]); b = np.linalg.lstsq(X, y, rcond=None)[0]; return b[1], b[2]
# three dimensions of merit; first look and second look receive signals of different precision on each
sx = np.array([1.0, 1.0, 1.0]); s0 = np.array([1.0, 0.8, 0.9]); s1 = np.array([0.5, 1.5, 4.0]); a = np.array([0.7, 1.0, 0.35])
X = rng.normal(0, sx, (n, 3)); z0 = X + rng.normal(0, s0, (n, 3)); z1 = X + rng.normal(0, s1, (n, 3))
E0 = (z0 / s0 ** 2) / (1 / sx ** 2 + 1 / s0 ** 2); E1 = (z0 / s0 ** 2 + z1 / s1 ** 2) / (1 / sx ** 2 + 1 / s0 ** 2 + 1 / s1 ** 2)
T1 = X @ a; w = rng.normal(0, 1, n)                      # w: a quirk of the first look that the panel knows about
M0 = 5 + 2 * (E0 @ a) + 0.6 * w; M1 = 5 + 2 * (E1 @ a); D = M1 - M0     # posted scores are affine in the panel's estimates: E[T1 | F1] = (M1 - 5) / 2
V0, VD, S = M0.var(), D.var(), -np.cov(M0, D)[0, 1]
Ya = 3 + 1.5 * T1 + rng.normal(0, 2, n); b0, bD = proj(Ya, M0, D); CHK["theorem2_affine"] = {"lambda": round(float(bD / b0), 4), "theta": round(float(bD - b0), 4), "corr_M0_D": round(float(np.corrcoef(M0, D)[0, 1]), 3)}
Yb = (T1 + rng.normal(0, 1.0, n) > 1.2).astype(float); bins = np.round(M1 / 0.1).astype(int); g = pd.factorize(bins)[0]; cnt = np.bincount(g); dmn = lambda x: x - (np.bincount(g, weights=x) / cnt)[g]
CHK["remark1_binary_equal_final"] = round(float((dmn(D) @ dmn(Yb)) / (dmn(D) @ dmn(D))), 4); CHK["remark1_binary_first_look_slope"] = round(float(proj(Yb, M0, D)[0]), 4)
C0 = np.array([np.cov(X[:, k], M0)[0, 1] for k in range(3)]); CD = np.array([np.cov(X[:, k], D)[0, 1] for k in range(3)]); om = a * C0 / (a @ C0); nu = a * CD / (a @ CD)
CHK["shares"] = {"omega": [round(float(v), 3) for v in om], "nu": [round(float(v), 3) for v in nu]}
res = []
for name, beta in (("weights soundness-like dimension less", np.array([0.3, 1.0, 1.2])), ("weights it more", np.array([1.4, 0.6, 0.2])), ("the panel's own weights", a)):
    Y = X @ beta + rng.normal(0, 2, n); b0, bD = proj(Y, M0, D); lam = bD / b0; rho = beta / a
    t_def = ((beta @ CD) / (a @ CD)) / ((beta @ C0) / (a @ C0)); t_sh = (nu @ rho) / (om @ rho); lam_f = (S * (V0 - S) + t_def * V0 * (VD - S)) / (VD * (V0 - S) + t_def * S * (VD - S))
    res.append({"yardstick": name, "lambda_regression": round(float(lam), 4), "lambda_formula": round(float(lam_f), 4), "t_definition": round(float(t_def), 4), "t_from_shares": round(float(t_sh), 4), "range": [round(float(rho.min() / (om @ rho)), 3), round(float(rho.max() / (om @ rho)), 3)]})
CHK["theorem3"] = res
# Theorem 1: any function of the first ratings and outside influences leaves the revision without predictive power given the first ratings
m = 1_000_000; T = rng.normal(5.2, 1.0, m); R0 = np.clip(np.rint(T[:, None] + rng.normal(0, 0.5, m)[:, None] + rng.standard_t(3, (m, 4)) * 0.7), 1, 10)
med = np.median(R0, axis=1); spread = R0.max(1) - R0.min(1); P = rng.random((m, 4)); R1 = R0 + (P < 0.15 + 0.05 * (med[:, None] - 5)) * 0.5 * (R0.max(1)[:, None] - R0) * (spread[:, None] > 2)   # raises that depend on level, spread and chance
D1 = R1.mean(1) - R0.mean(1); key = np.sort(R0, axis=1).astype(int) @ np.array([11 ** 3, 11 ** 2, 11, 1]); gg = pd.factorize(key)[0]; c2 = np.bincount(gg); dm2 = lambda x: x - (np.bincount(gg, weights=x) / c2)[gg]
out = {}
for nm, yv in (("linear", T + rng.normal(0, 2, m)), ("binary", (T + rng.normal(0, 1.5, m) > 6.3).astype(float)), ("count", rng.poisson(np.exp(0.4 * T)).astype(float))):
    b0, bD = proj(yv, R0.mean(1), D1); out[nm] = {"corr_Y_D": round(float(np.corrcoef(yv, D1)[0, 1]), 3), "revised_point_mean_fixed": round(float(bD), 4), "first_look_point": round(float(b0), 4), "revised_point_all_first_ratings_fixed": round(float((dm2(D1) @ dm2(yv)) / (dm2(D1) @ dm2(D1))), 4)}
CHK["theorem1"] = out
json.dump(CHK, open(os.path.join(os.environ["CS_WORKDIR"], ".cache", "paper_checks_v11.json"), "w"), indent=1)
for k, v in CHK.items(): print(k, "->", json.dumps(v))
