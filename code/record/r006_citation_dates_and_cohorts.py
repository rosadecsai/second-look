# Record of the analysis, cell 6 of the notebook (2026-12-18 17:40 UTC+1).
# Dates of the citation counts; value of a gained point in five cohorts.
# Reads: audit_tab.pkl.  Writes: audit_res1.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, math, pickle, collections
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
D = "/home/claude/data"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
TAB = pickle.load(open(os.path.join(CACHE, "audit_tab.pkl"), "rb"))["TAB"]
rng = np.random.default_rng(20261218)

# ---------- B1. ¿De cuándo son las citas?
def gs_of(path):
    out = {}
    for p in json.load(open(path, encoding="utf-8")):
        try:
            out[p.get("id")] = float(p.get("gs_citation"))
        except Exception:
            pass
    return out
print("=== B1. Evolución de las citas guardadas en el repositorio (artículos aceptados de cada cohorte)")
HIST = {}
for y, labs in ((2023, ["20231111", "20240605", "20250612"]), (2024, ["20240229", "20240605", "20241029", "20250208", "20250612"]), (2025, ["20250225", "20250512", "20250830"])):
    acc_ids = TAB[y].index[TAB[y].acc == 1]; last = TAB[y].gs
    for lab in labs:
        g = pd.Series(gs_of(f"{D}/cit/iclr{y}_{lab}.json")); HIST[(y, lab)] = g
        a = g.reindex(acc_ids); ok = a[a >= 0]
        both = pd.concat([ok, last.reindex(ok.index)], axis=1).dropna()
        print(f"   ICLR {y}, versión {lab[:4]}-{lab[4:6]}-{lab[6:]}: aceptados con citas {len(ok):5d}; mediana {ok.median() if len(ok) else float('nan'):6.1f}; total {ok.sum():9.0f}; iguales a la versión actual {np.mean(both.iloc[:,0] == both.iloc[:,1]) if len(both) else float('nan'):.1%}")
    a = last.reindex(acc_ids); a = a[a >= 0]; print(f"   ICLR {y}, versión actual: aceptados con citas {len(a)}; mediana {a.median():.1f}; total {a.sum():.0f}")
for y in (2021, 2022):
    a = TAB[y].gs[TAB[y].acc == 1]; a = a[a >= 0]; print(f"   ICLR {y}, versión actual: aceptados con citas {len(a)}; mediana {a.median():.1f}; total {a.sum():.0f}")

# ---------- B2. Regresiones por cohorte
def prep(y, same_n=True):
    T = TAB[y].copy(); T = T[T.acc.notna() & (T.gs >= 0) & (T.n0 >= 3) & (T.n1 >= 3)]
    if same_n: T = T[T.n0 == T.n1]
    T["d"] = T.m1 - T.m0; T["lc"] = np.log1p(T.gs); return T
def fit_ratio(T, ycol="lc", extra=None, B=500):
    cols = [np.ones(len(T)), T.m0.values, T.d.values] + ([] if extra is None else extra)
    X = np.column_stack(cols); yv = T[ycol].values
    b = np.linalg.lstsq(X, yv, rcond=None)[0]; bs = []
    for _ in range(B):
        i = rng.integers(0, len(T), len(T)); q = np.linalg.lstsq(X[i], yv[i], rcond=None)[0]; bs.append(q[2] / q[1])
    return b[1], b[2], b[2] / b[1], np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def dummies(s):
    lv = [v for v in sorted(set(s)) if v != ""][1:] if "" not in set(s) else [v for v in sorted(set(s)) if v != ""]
    return [(s == v).astype(float).values for v in lv]
print("\n=== B2. Peso de un punto de cambio frente a un punto inicial (lambda), por cohorte; log(1+citas)")
RES = []
for y in (2021, 2022, 2023, 2024, 2025):
    T = prep(y); A = T[T.acc == 1]; Rj = T[T.acc == 0]
    print(f"\nICLR {y}: decididos {len(T)} (aceptados {len(A)}); mediana de citas en aceptados {A.gs.median():.0f}; Spearman(citas, inicial) {spearmanr(A.m0, A.lc)[0]:.3f}; Spearman(citas, final) {spearmanr(A.m1, A.lc)[0]:.3f}")
    specs = [("solo aceptados", A, None), ("aceptados + categoría (spotlight/oral)", A, dummies(A.tier)),
             ("todos + categoría (poster/spotlight/oral)", T, dummies(T.tier)), ("todos, sin controlar la aceptación", T, None), ("solo rechazados", Rj, None)]
    for name, M, ex in specs:
        b0, bd, lam, lo, hi = fit_ratio(M, extra=ex)
        RES.append(dict(year=y, spec=name, n=len(M), b_ini=b0, b_cambio=bd, lam=lam, lo=lo, hi=hi))
        print(f"   {name:42s} n={len(M):5d}  coef. inicial {b0:6.3f}  coef. cambio {bd:6.3f}  lambda {lam:5.2f} [IC95 {lo:5.2f}, {hi:5.2f}]")
R = pd.DataFrame(RES)
pickle.dump({"R": R, "HIST": HIST}, open(os.path.join(CACHE, "audit_res1.pkl"), "wb"), protocol=4)
