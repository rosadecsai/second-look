"""Checks: the rating scale edition by edition and the share of papers with a raise, what
reviewers who raised their rating changed on the 2025 form, the scale recoded 1 to 6, and
the count model at equal final score without and with controls.

Writes output/paper_numbers_v14_checks.json.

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
T = load("audit_tab.pkl"); TAB = T["TAB"]; RL = load("rev_long.pkl")
J = load("openalex_final_join.pkl"); j, t5 = J["j"].copy(), J["t5"].copy(); M = load("audit_res4.pkl")["M"]; K = load("controls_v14.pkl")
print("duplicate (year, id) in the controls:", int(K.duplicated(["year", "id"]).sum())); K = K.drop_duplicates(["year", "id"])
print("TAB columns:", {y: list(TAB[y].columns)[:25] for y in (2021, 2024)}); print(TAB[2022].head(2).T.to_string()[:900])
V = {}
# ---- the rating scale, edition by edition, and the share of papers with a raise
V["scale"] = {str(y): sorted(float(x) for x in pd.unique(RL[y].rating0.dropna())) for y in (2024, 2025)}
desc = {}
for y in sorted(TAB):
    t = TAB[y]; t = t[t.m0.notna() & t.m1.notna()]; d = t.m1 - t.m0; desc[str(y)] = {"n": len(t), "raised": round(100 * float((d > 1e-9).mean()), 1), "lowered": round(100 * float((d < -1e-9).mean()), 1), "mean_revision": round(float(d.mean()), 3), "mean_first_look": round(float(t.m0.mean()), 2), "mean_final": round(float(t.m1.mean()), 2)}
allt = pd.concat([TAB[y][TAB[y].m0.notna() & TAB[y].m1.notna()].assign(year=y) for y in TAB]); da = allt.m1 - allt.m0
desc["all"] = {"n": len(allt), "raised": round(100 * float((da > 1e-9).mean()), 1), "lowered": round(100 * float((da < -1e-9).mean()), 1), "mean_revision": round(float(da.mean()), 3)}
V["by_edition"] = desc; print("by edition:", json.dumps(desc))
# ---- what reviewers who raised their rating changed on the 2025 form
r = RL[2025].dropna(subset=["rating0", "rating1"]); up = r[r.rating1 > r.rating0]
V["raisers_2025"] = {"n": len(up), "mean_raise": round(float((up.rating1 - up.rating0).mean()), 2)} | {s_: round(100 * float((up[s_ + "1"] != up[s_ + "0"]).mean()), 1) for s_ in ("soundness", "contribution", "presentation")} | {s_ + "_up": round(100 * float((up[s_ + "1"] > up[s_ + "0"]).mean()), 1) for s_ in ("soundness", "contribution", "presentation")}
print("raisers 2025:", V["raisers_2025"])
# ---- samples
for df in (j, t5): df["acc"] = (df.status != "Reject").astype(int); df["m1"] = df.m0 + df.d; df["b"] = np.round(df.m1 / 0.25).astype(int); df["oa_n"] = df.cited_sum.fillna(0).astype(float)
cols = ["id", "year", "status", "acc", "m0", "d", "m1", "oa", "oa_n", "b"]; ALL = pd.concat([j[cols], t5[cols]], ignore_index=True).merge(K, on=["year", "id"], how="left")
Mp = M[M.year <= 2025].copy(); Mp["pubf"] = Mp["pub"].astype(float); Mp = Mp.merge(K, on=["year", "id"], how="left"); print("later-acceptance sample:", len(Mp), "| citations sample:", len(ALL))
CT = ["lna", "lrec", "top20", "has_us", "has_cn", "has_prof", "has_inst"]
def design(df, xcols, spec):
    W = [df[xcols].values.astype(float)]
    if spec == "both":
        W.append(df[CT].fillna(0).values.astype(float)); code = pd.factorize(df.year.astype(str) + "_" + df.topic.astype(str))[0]; Dm = np.zeros((len(df), code.max() + 1)); Dm[np.arange(len(df)), code] = 1.0; W.append(Dm)
    return np.column_stack(W)
def fit(y, X, g, k):
    n = len(y); ng = g.max() + 1; G = sp.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, ng)); cnt = np.maximum(np.asarray(G.sum(0)).ravel(), 1.0); Xd = X - G @ ((G.T @ X) / cnt[:, None]); yd = y - G @ ((G.T @ y) / cnt)
    return np.linalg.lstsq(Xd.T @ Xd, Xd.T @ yd, rcond=1e-10)[0][:k]
def run(df, ycol, xcols, gcols, spec="none", reps=400, seed=29):
    df = df.dropna(subset=[ycol] + xcols).reset_index(drop=True); X = design(df, xcols, spec); y = df[ycol].values.astype(float); g = pd.factorize(pd.MultiIndex.from_frame(df[gcols].astype(str)))[0]; k = len(xcols); b = fit(y, X, g, k)
    rng = np.random.default_rng(seed); yrs = df.year.values; ix = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; bs = np.array([fit(y[i], X[i], g[i], k) for i in (np.concatenate([rng.choice(a, len(a)) for a in ix]) for _ in range(reps))]); q = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
    out = {"n": len(df)} | {c: [round(float(b[i]), 4)] + q(bs[:, i]) for i, c in enumerate(xcols)}
    if k == 2: out["lam"] = [round(float(b[1] / b[0]), 3)] + q(bs[:, 1] / bs[:, 0])
    return out
# ---- the six steps of the scale coded 1 to 6 (2024 and 2025, where each reviewer's first and last rating are known)
P = []
for y in (2024, 2025):
    r = RL[y].dropna(subset=["rating0", "rating1"]).copy(); steps = {v: i + 1 for i, v in enumerate(sorted(pd.unique(pd.concat([r.rating0, r.rating1]))))}; print(y, "scale steps:", steps)
    r["k0"] = r.rating0.map(steps); r["k1"] = r.rating1.map(steps); g = r.groupby("id"); p = pd.DataFrame({"m0r": g.k0.mean(), "m1r": g.k1.mean(), "m0p": g.rating0.mean(), "m1p": g.rating1.mean()}); p["year"] = y; P.append(p.reset_index())
P = pd.concat(P, ignore_index=True); P["dr"] = P.m1r - P.m0r; P["dp"] = P.m1p - P.m0p
A2 = ALL[ALL.year >= 2024].merge(P, on=["year", "id"]); M2 = Mp[Mp.year >= 2024].merge(P, on=["year", "id"]); print("recoding samples:", len(M2), len(A2), "| corr of the two codings of the first look %.3f, of the revision %.3f" % (np.corrcoef(P.m0r, P.m0p)[0, 1], np.corrcoef(P.dr, P.dp)[0, 1]))
rec = {}
for lab, df, ycol in (("later_not_accepted", M2, "pubf"), ("cit_accepted", A2[A2.acc == 1], "oa"), ("cit_rejected", A2[A2.acc == 0], "oa")):
    a = run(df.rename(columns={"m0": "m0x", "d": "dx"}).rename(columns={"m0p": "m0", "dp": "d"}), ycol, ["m0", "d"], ["year", "status"]); b = run(df.rename(columns={"m0": "m0x", "d": "dx"}).rename(columns={"m0r": "m0", "dr": "d"}), ycol, ["m0", "d"], ["year", "status"])
    rec[lab] = {"n": a["n"], "points": {"m0": a["m0"], "d": a["d"], "lam": a["lam"]}, "steps": {"m0": b["m0"], "d": b["d"], "lam": b["lam"]}}; print("recoding", lab, json.dumps(rec[lab]))
V["recoding"] = rec
# ---- count model at equal final score, without and with controls (OpenAlex, 2021-2025)
def cpois(y, X, g):
    ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); keep = tot[g] > 0; y, X, g = y[keep], X[keep], pd.factorize(g[keep])[0]; ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); b = np.zeros(X.shape[1])
    n = len(y); G = sp.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, ng))
    for _ in range(60):
        e = np.exp(np.clip(X @ b, -30, 30)); mu = tot[g] * e / (G.T @ e)[g]; Xm = X * mu[:, None]; S_ = G.T @ Xm; H = X.T @ Xm - (S_ / tot[:, None]).T @ S_
        step = np.linalg.lstsq(H, X.T @ (y - mu), rcond=1e-10)[0]; b = b + step
        if np.max(np.abs(step)) < 1e-7: break
    return b
def prun(df, spec, reps=120, seed=41):
    df = df.reset_index(drop=True); X = design(df, ["d"], spec); y = df.oa_n.values; g = pd.factorize(pd.MultiIndex.from_frame(df[["year", "status", "b"]].astype(str)))[0]; b = cpois(y, X, g)[0]
    rng = np.random.default_rng(seed); yrs = df.year.values; ix = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; bs = [cpois(y[i], X[i], g[i])[0] for i in (np.concatenate([rng.choice(a, len(a)) for a in ix]) for _ in range(reps))]
    return [round(float(b), 4)] + [round(float(x), 4) for x in np.nanpercentile(bs, [2.5, 97.5])]
V["poisson_equal_final"] = {}
for lab, df in (("accepted", ALL[ALL.acc == 1]), ("rejected", ALL[ALL.acc == 0])):
    V["poisson_equal_final"][lab] = {"none": prun(df, "none"), "both": prun(df, "both")}; print("count model, equal final score,", lab, V["poisson_equal_final"][lab], "(%.0f s)" % (time.time() - t0))
# ---- percentages that the text quotes
V["shares"] = {"fresh_panel_share_of_not_accepted": round(100 * 743 / len(Mp), 1), "later_accepted_share": round(100 * float(Mp.pubf.mean()), 1), "n_later": len(Mp), "resub_3_2": None}
json.dump(V, open(os.path.join(C, "paper_numbers_v14_checks.json"), "w"), indent=1); print("saved (%.0f s)" % (time.time() - t0))
