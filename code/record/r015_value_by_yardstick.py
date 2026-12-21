# Record of the analysis, cell 15 of the notebook (2026-12-18 17:51 UTC+1).
# Table of the value of a gained point by yardstick (first draft of Figure 2).
# Reads: audit_res*.pkl, audit_match.pkl.  Writes: fig_rows.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, pickle, math
import numpy as np, pandas as pd
D = "/home/claude/data"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); rng = np.random.default_rng(31)
r4 = pickle.load(open(os.path.join(CACHE, "audit_res4.pkl"), "rb")); M, V = r4["M"], r4["V"]
mm = pickle.load(open(os.path.join(CACHE, "audit_match.pkl"), "rb")); C, sd0 = mm["C"].copy(), mm["sd0"]

def fe_ratio(df, ycol, x0, xd, gcols, ctrl=(), B=600):
    Zm = df[[ycol, x0, xd] + list(ctrl)].values.astype(float); g = df.groupby(gcols, sort=False).ngroup().values
    def est(idx):
        ZZ = Zm[idx]; Zd = ZZ - pd.DataFrame(ZZ).groupby(g[idx]).transform("mean").values
        return np.linalg.lstsq(Zd[:, 1:], Zd[:, 0], rcond=None)[0]
    b = est(np.arange(len(df))); bs = [(lambda q: q[1] / q[0])(est(rng.integers(0, len(df), len(df)))) for _ in range(B)]
    return b[1] / b[0], np.percentile(bs, 2.5), np.percentile(bs, 97.5)
rows = []
# 1) publicación posterior (no aceptados 2021-2025)
df = M[M.year <= 2025]; lam, lo, hi = fe_ratio(df, "pub", "m0s", "ds", ["year", "status"]); rows.append(("Publicación posterior en otro congreso", len(df), lam, lo, hi))
# 2) comité nuevo al año siguiente
C["m0s"] = C.m0 / C.year.map(sd0); C["ds"] = C.d / C.year.map(sd0); df = C[(C.cos >= 0.55) & (C.year <= 2025)]
lam, lo, hi = fe_ratio(df, "z", "m0s", "ds", ["year"]); rows.append(("Nota de un comité nuevo al año siguiente", len(df), lam, lo, hi))
# 3) decisión de los nuevos area chairs en ICLR 2026 (cambios borrados), logit
def fnum(x):
    try: return float(x)
    except Exception: return None
def revs_of(path, with_status=False):
    out = {}
    for p in json.load(open(path, encoding="utf-8")):
        r = p.get("rating") or ""; ids = (p.get("reviewers") or "").split(";") if p.get("reviewers") else []
        rs = [fnum(x) for x in r.split(";")] if r else []
        out[p.get("id")] = (dict(zip(ids, rs)) if len(ids) == len(rs) else {}, p.get("status") or "")
    return out
a26 = revs_of(f"{D}/snap/iclr2026_1112.json"); b26 = revs_of(f"{D}/snap/iclr2026_1126.json"); f26 = revs_of(f"{D}/paperlists/iclr2026_lfs.json")
R = []
for i, (a, _) in a26.items():
    if i not in b26 or i not in f26: continue
    st = f26[i][1]; acc = 1 if st in ("Poster", "Oral", "Spotlight") else (0 if st == "Reject" else None)
    b = b26[i][0]; k = [r for r in a if r in b and a[r] is not None and b[r] is not None]
    if acc is None or len(k) < 3: continue
    R.append((acc, np.mean([a[r] for r in k]), np.mean([b[r] for r in k]) - np.mean([a[r] for r in k])))
R = np.array(R, float); X = np.c_[np.ones(len(R)), R[:, 1], R[:, 2]]
def logit(X, y, it=60):
    w = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w)); w = w + np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
    return w
w = logit(X, R[:, 0]); bs = []
for _ in range(500):
    i = rng.integers(0, len(R), len(R)); ww = logit(X[i], R[i, 0]); bs.append(ww[2] / ww[1])
rows.append(("Decisión de los nuevos area chairs (ICLR 2026)", len(R), w[2] / w[1], np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
# 4) citas, 2021-2024
G = ["year", "tier", "acc"]; base = ["lna", "us", "cn"] + [f"inst{j}" for j in range(30)] + ["amax", "amean", "lgsv"]
lam, lo, hi = fe_ratio(V, "lc", "m0", "d", G); rows.append(("Citas, sin controles", len(V), lam, lo, hi))
lam, lo, hi = fe_ratio(V, "lc", "m0", "d", G, ctrl=base); rows.append(("Citas, con controles de prestigio y difusión", len(V), lam, lo, hi))
T = pd.DataFrame(rows, columns=["criterio", "n", "lam", "lo", "hi"])
print(T.round(2).to_string(index=False))
pickle.dump(T, open(os.path.join(CACHE, "fig_rows.pkl"), "wb"), protocol=4)
