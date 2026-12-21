# Record of the analysis, cell 10 of the notebook (2026-12-18 17:44 UTC+1).
# The new-panel yardstick with the larger resubmission sample.
# Reads: audit_match.pkl.  Writes: -.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, math
import numpy as np, pandas as pd
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
m = pickle.load(open(os.path.join(CACHE, "audit_match.pkl"), "rb")); C, sd0 = m["C"].copy(), m["sd0"]
rng = np.random.default_rng(17)
C["m0s"] = C.m0 / C.year.map(sd0); C["ds"] = C.d / C.year.map(sd0); C["m1s"] = C.m0s + C.ds
C["bin"] = np.floor(C.m1s / 0.25); C["bin0"] = np.floor(C.m0s / 0.25)

def within(df, ycol, xcols, gcols, B=800):
    g = df.groupby(gcols, sort=False).ngroup().values; Zm = df[[ycol] + xcols].values.astype(float)
    def est(idx):
        ZZ = Zm[idx]; Zd = ZZ - pd.DataFrame(ZZ).groupby(g[idx]).transform("mean").values
        return np.linalg.lstsq(Zd[:, 1:], Zd[:, 0], rcond=None)[0]
    b = est(np.arange(len(df))); bs = np.array([est(rng.integers(0, len(df), len(df)))[0] for _ in range(B)])
    return b[0], np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def ratio(df, B=800):
    X = np.column_stack([pd.get_dummies(df.year).values.astype(float), df.m0s.values, df.ds.values]); yv = df.z.values
    b = np.linalg.lstsq(X, yv, rcond=None)[0]; bs = []
    for _ in range(B):
        i = rng.integers(0, len(df), len(df)); q = np.linalg.lstsq(X[i], yv[i], rcond=None)[0]; bs.append(q[-1] / q[-2])
    return b[-2], b[-1], b[-1] / b[-2], np.percentile(bs, 2.5), np.percentile(bs, 97.5)

for tau in (0.55, 0.65, 0.45):
    Q = C[C.cos >= tau]
    print(f"\n===== parecido de resúmenes >= {tau}: {len(Q)} reenvíos | por año de origen: {Q.groupby('year').size().to_dict()} | con alguna subida: {int((Q.d > 1e-9).sum())}")
    for name, df in [("2021-2025 -> año siguiente (ciclos completos)", Q[Q.year <= 2025]), ("2026 -> 2027 (cambios borrados)", Q[Q.year == 2026]), ("todos", Q)]:
        b0, bd, lam, lo, hi = ratio(df)
        th, tlo, thi = within(df, "z", ["ds"], ["year", "bin", "status"]); ka, klo, khi = within(df, "z", ["ds"], ["year", "bin0", "status"])
        print(f"  {name}: n={len(df)}; con subida {int((df.d > 1e-9).sum())}\n     coef. inicial {b0:.3f}, coef. cambio {bd:.3f} -> lambda {lam:.2f} [IC95 {lo:.2f}, {hi:.2f}]"
              f"\n     a igual nota FINAL: theta = {th:+.3f} [IC95 {tlo:+.3f}, {thi:+.3f}]  |  a igual nota INICIAL: kappa = {ka:+.3f} [IC95 {klo:+.3f}, {khi:+.3f}]")
Q = C[(C.cos >= 0.55) & (C.year <= 2025)]
print("\ncorrelación entre la nota del comité nuevo y: nota inicial del año anterior", round(np.corrcoef(Q.z, Q.m0s)[0, 1], 3), "| nota final del año anterior", round(np.corrcoef(Q.z, Q.m1s)[0, 1], 3), "| n =", len(Q))
