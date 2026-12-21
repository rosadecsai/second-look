"""Later acceptance and citations with and without controls for topic and authors, by
decision; how the controls relate to first-look scores and revisions; Cai and Wang's
design with their kind of controls; estimates by edition.

Writes output/paper_numbers_v14_controls.json.

This is the analysis code as it was run on 20 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import os, pickle, json, time
import numpy as np, pandas as pd
import scipy.sparse as sp
C = OUT; t0 = time.time()
J = load("openalex_final_join.pkl"); j, t5 = J["j"].copy(), J["t5"].copy(); M = load("audit_res4.pkl")["M"]; K = load("controls_v14.pkl")
for df in (j, t5): df["acc"] = (df.status != "Reject").astype(int); df["m1"] = df.m0 + df.d; df["b"] = np.round(df.m1 / 0.25).astype(int); df["oa_n"] = df.cited_sum.fillna(0).astype(float)
j["gs_n"] = j.gs.astype(float); cols = ["id", "year", "status", "acc", "m0", "d", "m1", "oa", "oa_n", "b"]
ALL = pd.concat([j[cols], t5[cols]], ignore_index=True).merge(K, on=["year", "id"], how="left"); GS = j[cols + ["lc", "gs_n"]].merge(K, on=["year", "id"], how="left")
Mp = M[M.year <= 2025].copy(); Mp["pubf"] = Mp["pub"].astype(float); Mp["b"] = np.round((Mp.m0 + Mp.d) / 0.25).astype(int); Mp = Mp.merge(K, on=["year", "id"], how="left")
print("controls matched:", ALL.topic.notna().mean().round(4), GS.topic.notna().mean().round(4), Mp.topic.notna().mean().round(4), "| n:", len(ALL), len(GS), len(Mp))
hi = {2021: 7.0, 2022: 6.75, 2023: 6.75, 2024: 7.0, 2025: 7.0}; lo = {2021: 5.0, 2022: 4.75, 2023: 4.75, 2024: 4.75, 2025: 4.75}
ALL["safe"] = (ALL.acc == 1) & (ALL.b >= ALL.year.map(hi) / 0.25); ALL["far"] = (ALL.acc == 0) & (ALL.b <= ALL.year.map(lo) / 0.25)
CT = ["lna", "lrec", "top20", "has_us", "has_cn", "has_prof", "has_inst"]
def design(df, xcols, spec, field_col="topic"):
    W = [df[xcols].values.astype(float)]
    if spec in ("authors", "both"): W.append(df[CT].fillna(0).values.astype(float))
    if spec in ("field", "both"):
        code = pd.factorize(df.year.astype(str) + "_" + df[field_col].astype(str))[0]; Dm = np.zeros((len(df), code.max() + 1)); Dm[np.arange(len(df)), code] = 1.0; W.append(Dm)
    return np.column_stack(W)
def fit(y, X, g, k):
    n = len(y); ng = g.max() + 1; G = sp.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, ng)); cnt = np.maximum(np.asarray(G.sum(0)).ravel(), 1.0)
    Xd = X - G @ ((G.T @ X) / cnt[:, None]); yd = y - G @ ((G.T @ y) / cnt)
    return np.linalg.lstsq(Xd.T @ Xd, Xd.T @ yd, rcond=1e-10)[0][:k]
def run(df, ycol, xcols, gcols, spec, reps=300, seed=17, field_col="topic"):
    df = df.dropna(subset=[ycol] + xcols).reset_index(drop=True); X = design(df, xcols, spec, field_col); y = df[ycol].values.astype(float); g = pd.factorize(pd.MultiIndex.from_frame(df[gcols].astype(str)))[0]; k = len(xcols)
    b = fit(y, X, g, k); out = {"n": len(df)}
    if reps:
        rng = np.random.default_rng(seed); yrs = df.year.values; ix = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; bs = np.array([fit(y[i], X[i], g[i], k) for i in (np.concatenate([rng.choice(a, len(a)) for a in ix]) for _ in range(reps))])
        q = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
    else: bs = None; q = lambda v: []
    for i, c in enumerate(xcols): out[c] = [round(float(b[i]), 4)] + (q(bs[:, i]) if reps else [])
    if k == 2: out["lam"] = [round(float(b[1] / b[0]), 3)] + (q(bs[:, 1] / bs[:, 0]) if reps else []); out["theta"] = [round(float(b[1] - b[0]), 4)] + (q(bs[:, 1] - bs[:, 0]) if reps else [])
    return out
R = {}
def block(name, df, ycol, gdec=("year", "status")):
    r = {}
    for spec in ("none", "both"): r[spec] = {"value": run(df, ycol, ["m0", "d"], list(gdec), spec), "equal_final": run(df, ycol, ["d"], list(gdec) + ["b"], spec)["d"]}
    for spec in ("field", "authors"): r[spec] = {"value": run(df, ycol, ["m0", "d"], list(gdec), spec, reps=0), "equal_final": run(df, ycol, ["d"], list(gdec) + ["b"], spec, reps=0)["d"]}
    R[name] = r; print(name, "| n", r["none"]["value"]["n"], "| none: b0 %s bD %s lam %s | eqfinal %s" % (r["none"]["value"]["m0"], r["none"]["value"]["d"], r["none"]["value"]["lam"], r["none"]["equal_final"]))
    print("     both: b0 %s bD %s lam %s | eqfinal %s | field only lam %s eq %s | authors only lam %s eq %s  (%.0f s)" % (r["both"]["value"]["m0"], r["both"]["value"]["d"], r["both"]["value"]["lam"], r["both"]["equal_final"], r["field"]["value"]["lam"], r["field"]["equal_final"], r["authors"]["value"]["lam"], r["authors"]["equal_final"], time.time() - t0))
block("cit_oa_accepted", ALL[ALL.acc == 1], "oa"); block("cit_oa_rejected", ALL[ALL.acc == 0], "oa"); block("cit_gs_accepted", GS[GS.acc == 1], "lc"); block("cit_gs_rejected", GS[GS.acc == 0], "lc")
block("cit_oa_far_above", ALL[ALL.safe], "oa"); block("cit_oa_far_below", ALL[ALL.far], "oa")
block("later_not_accepted", Mp, "pubf"); block("later_rejected", Mp[Mp.status == "Reject"], "pubf")
# ---- how the controls relate to first-look scores, to revisions and to citations (within edition and decision)
rel = {}
for lab, df in (("accepted", ALL[ALL.acc == 1]), ("rejected", ALL[ALL.acc == 0])):
    rel[lab] = {yc: {c: v for c, v in zip(CT, [round(float(x), 4) for x in fit(df[yc].values.astype(float), design(df, [], "authors"), pd.factorize(df.year)[0], len(CT))])} for yc in ("m0", "d", "oa")}
    print("controls ->", lab, {yc: {c: rel[lab][yc][c] for c in ("lrec", "top20", "lna")} for yc in rel[lab]})
R["controls_vs_scores"] = rel
# ---- Cai and Wang's design on the accepted papers of ICLR 2024, with their kind of controls (official primary area; team, record, institution)
def cpois(y, X, g):
    ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); keep = tot[g] > 0; y, X, g = y[keep], X[keep], pd.factorize(g[keep])[0]; ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); b = np.zeros(X.shape[1])
    for _ in range(80):
        e = np.exp(np.clip(X @ b, -30, 30)); mu = tot[g] * e / np.bincount(g, weights=e, minlength=ng)[g]; Xm = X * mu[:, None]; S_ = np.column_stack([np.bincount(g, weights=Xm[:, k], minlength=ng) for k in range(X.shape[1])]); H = X.T @ Xm - (S_ / tot[:, None]).T @ S_
        step = np.linalg.lstsq(H, X.T @ (y - mu), rcond=1e-10)[0]; b = b + step
        if np.max(np.abs(step)) < 1e-8: break
    return b
A24 = GS[(GS.year == 2024) & (GS.acc == 1)].merge(ALL[["year", "id", "oa", "oa_n"]].rename(columns={"oa": "oa_l", "oa_n": "oa_c"}), on=["year", "id"]).reset_index(drop=True); A24["amt"] = A24.d.clip(lower=0); A24["up"] = (A24.d > 1e-9).astype(float); A24["fin"] = A24.m1.round(2).astype(str)
print("accepted 2024:", len(A24), "| primary areas:", A24.area.nunique(), "| share with a raise %.2f" % (100 * A24.up.mean()))
def cw(ycol, xcol, kind, spec, reps=300, seed=23):
    df = A24; X = design(df, [xcol], spec, field_col="area"); y = df[ycol].values.astype(float); g = pd.factorize(df.fin)[0]
    if kind == "poisson": X = X - X.mean(0) * 0   # the count model takes the design as it is
    f = (lambda yy, XX, gg: cpois(yy, XX, gg)[0]) if kind == "poisson" else (lambda yy, XX, gg: fit(yy, XX, gg, 1)[0])
    b = f(y, X, g); rng = np.random.default_rng(seed); bs = [f(y[i], X[i], g[i]) for i in (rng.integers(0, len(df), len(df)) for _ in range(reps))]
    return [round(float(b), 4)] + [round(float(x), 4) for x in np.nanpercentile(bs, [2.5, 97.5])]
R["cw_2024"] = {"n": len(A24)}
for src, yl, yn in (("gs", "lc", "gs_n"), ("oa", "oa_l", "oa_c")):
    for spec in ("none", "both"):
        R["cw_2024"][f"{src}_{spec}"] = {"log_per_point": cw(yl, "amt", "ols", spec), "log_any": cw(yl, "up", "ols", spec), "poisson_per_point": cw(yn, "amt", "poisson", spec, reps=200), "poisson_any": cw(yn, "up", "poisson", spec, reps=200)}
        print("cw", src, spec, json.dumps(R["cw_2024"][f"{src}_{spec}"]), "(%.0f s)" % (time.time() - t0))
# ---- by edition, with intervals
R["by_edition"] = {"later_not_accepted": {str(y): run(Mp[Mp.year == y], "pubf", ["m0", "d"], ["year", "status"], "none", reps=500)["lam"] for y in range(2021, 2026)}}
print("by edition, later acceptance:", R["by_edition"])
json.dump(R, open(os.path.join(C, "paper_numbers_v14_controls.json"), "w"), indent=1); print("saved (%.0f s)" % (time.time() - t0))
