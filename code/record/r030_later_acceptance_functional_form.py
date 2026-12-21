# Record of the analysis, cell 30 of the notebook (2026-12-18 18:34 UTC+1).
# Sensitivity of the later-acceptance yardstick to the functional form (linear, logit).
# Reads: audit_match.pkl, audit_res4.pkl.  Writes: model_q3.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle
import numpy as np, pandas as pd
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache")
rng = np.random.default_rng(20261218)
def dm(x, g):
    x = np.asarray(x, float); return x - pd.Series(x).groupby(np.asarray(g)).transform("mean").values
d4 = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb")); M = d4["M"]
Mp = M[M.year <= 2025].copy(); Mp["g"] = Mp.year.astype(str) + "|" + Mp.status
Mp["m1"] = Mp.m0 + Mp.d
def logit(X, y, it=60):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b)); grad = X.T @ (y - p); H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1]); step = np.linalg.solve(H, grad); b += step
        if np.max(np.abs(step)) < 1e-9: break
    return b
Dg = pd.get_dummies(Mp.g).values.astype(float); yv = Mp["pub"].values.astype(float)
def all_stats(ii):
    df = Mp.iloc[ii]; G = Dg[ii]; y = yv[ii]
    keep = G.sum(0) > 0; G = G[:, keep]
    o = {}
    # (1) linear projection, cohort x decision-category FE, raw and standardised
    for tag, a, b_ in (("lin_raw", "m0", "d"), ("lin_std", "m0s", "ds")):
        m0 = dm(df[a], df.g); d = dm(df[b_], df.g); yy = dm(y, df.g); bb = np.linalg.lstsq(np.c_[m0, d], yy, rcond=None)[0]
        o["lam_" + tag] = bb[1] / bb[0]; o["theta_" + tag] = bb[1] - bb[0]; o["b0_" + tag] = bb[0]
    # (2) logit with the same dummies
    bb = logit(np.c_[df.m0.values, df.d.values, G], y); o["lam_logit"] = bb[1] / bb[0]; o["theta_logit"] = bb[1] - bb[0]; o["b0_logit"] = bb[0]
    # (3) same final score, by bins of 0.25 of the final mean within cohort x category (linear probability), and the mirror test at equal initial score
    gb = df.g + "|" + np.floor(df.m1 / 0.25).astype(int).astype(str); d = dm(df.d, gb); yy = dm(y, gb); o["theta_bins_final"] = float(np.sum(d * yy) / np.sum(d * d))
    g0 = df.g + "|" + np.floor(df.m0 / 0.25).astype(int).astype(str); d = dm(df.d, g0); yy = dm(y, g0); o["kappa_bins_initial"] = float(np.sum(d * yy) / np.sum(d * d))
    return o
est = all_stats(np.arange(len(Mp))); keys = list(est)
ixb = [np.flatnonzero((Mp.year == y).values) for y in sorted(Mp.year.unique())]
B = 600; dr = np.empty((B, len(keys)))
for b in range(B):
    r = all_stats(np.concatenate([rng.choice(ix, len(ix)) for ix in ixb])); dr[b] = [r[k] for k in keys]
lo, hi = np.percentile(dr, [2.5, 97.5], axis=0)
print("later publication, non-accepted ICLR 2021-2025, n =", len(Mp), "| published later:", round(yv.mean(), 4))
for j, k in enumerate(keys): print(f"   {k:20s} {est[k]: .4f} [{lo[j]: .4f}, {hi[j]: .4f}]")
# probability by final score to see the shape of the link
t = Mp.assign(b=np.floor(Mp.m1 / 0.5) * 0.5).groupby("b")["pub"].agg(["mean", "size"]); print(t[t["size"] >= 100].round(3).T.to_string())
pickle.dump({k: (est[k], lo[j], hi[j]) for j, k in enumerate(keys)}, open(os.path.join(C, "model_q3.pkl"), "wb"))
