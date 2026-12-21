"""Checks on the citation results: medians, the role of later publication in the citations
of rejected papers, what each sub-score dimension allows (Theorem 3(i)), and the profile
of papers that gained a point at equal final score.

Writes output/paper_numbers_cit_final_c.json.

This is the analysis code as it was run on 20 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import os, pickle, json
import numpy as np, pandas as pd
C = OUT
J = load("openalex_final_join.pkl"); j, t5 = J["j"].copy(), J["t5"].copy(); RL = load("rev_long.pkl"); M = load("audit_res4.pkl")["M"]
for df in (j, t5):
    df["acc"] = (df.status != "Reject").astype(int); df["m1"] = df.m0 + df.d; df["oa_n"] = df.cited_sum.fillna(0).astype(float); df["b"] = np.round(df.m1 / 0.25).astype(int)
cols = ["id", "year", "status", "acc", "m0", "d", "m1", "oa", "oa_n", "b", "found"]; ALL = pd.concat([j[cols], t5[cols]], ignore_index=True)
H = {}
H["medians"] = {"gs_accepted_2021": float(j[(j.year == 2021) & (j.acc == 1)].gs.median()), "gs_accepted_2024": float(j[(j.year == 2024) & (j.acc == 1)].gs.median()), "oa_accepted_2021": float(j[(j.year == 2021) & (j.acc == 1)].oa_n.median()), "oa_accepted_2024": float(j[(j.year == 2024) & (j.acc == 1)].oa_n.median()),
                "oa_accepted_2025": float(t5[t5.acc == 1].oa_n.median()), "oa_rejected_2025": float(t5[t5.acc == 0].oa_n.median()), "located_2021_2024": int(j.found.sum()), "by_abstract_2021_2024": int((j.by == "abstract").sum()), "share_by_abstract": round(float((j.by == "abstract").sum() / j.found.sum()), 3), "n_accepted_all": int(ALL.acc.sum()), "n_rejected_all": int((ALL.acc == 0).sum())}
def gcode(df, cs): return pd.factorize(pd.MultiIndex.from_frame(df[cs].astype(str)))[0]
def ols(y, X, g):
    ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
    return np.linalg.lstsq(np.column_stack([dm(X[:, k]) for k in range(X.shape[1])]), dm(y), rcond=None)[0]
def boot(df, ycol, xcols, gcols, reps=500, seed=13, lam=False):
    df = df.dropna(subset=[ycol] + xcols).reset_index(drop=True)
    def one(s): return ols(s[ycol].values.astype(float), s[xcols].values.astype(float), gcode(s, gcols))
    b = one(df); rng = np.random.default_rng(seed); yrs = df.year.values; ix = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]
    bs = np.array([one(df.iloc[np.concatenate([rng.choice(i, len(i)) for i in ix])]) for _ in range(reps)]); q = lambda v: [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]
    out = {c: [round(float(b[k]), 4)] + q(bs[:, k]) for k, c in enumerate(xcols)} | {"n": len(df)}
    if lam: out["lam"] = [round(float(b[1] / b[0]), 3)] + q(bs[:, 1] / bs[:, 0]); out["theta"] = [round(float(b[1] - b[0]), 4)] + q(bs[:, 1] - bs[:, 0])
    return out
R = ALL[ALL.acc == 0].merge(M[["year", "id", "pub"]], on=["year", "id"], how="left"); H["rejected_pub"] = {"n": len(R), "with_pub_record": int(R["pub"].notna().sum()), "later_accepted_share": round(float(R["pub"].mean()), 4)}
R = R[R["pub"].notna()].copy(); R["pubs"] = R["pub"].astype(int).astype(str); R["pubf"] = R["pub"].astype(float)
H["rejected_pub"] |= {"all": boot(R, "oa", ["m0", "d"], ["year"], lam=True), "within_later_acceptance": boot(R, "oa", ["m0", "d"], ["year", "pubs"], lam=True), "later_accepted_only": boot(R[R["pub"] == 1], "oa", ["m0", "d"], ["year"], lam=True), "not_later_accepted_only": boot(R[R["pub"] == 0], "oa", ["m0", "d"], ["year"], lam=True),
                      "pub_on_scores": boot(R, "pubf", ["m0", "d"], ["year"], lam=True), "median_cit_pub1": float(R[R["pub"] == 1].oa_n.median()), "median_cit_pub0": float(R[R["pub"] == 0].oa_n.median()), "n_pub1": int((R["pub"] == 1).sum())}
Rg = j[j.acc == 0].merge(M[["year", "id", "pub"]], on=["year", "id"], how="left"); Rg = Rg[Rg["pub"].notna()].copy(); Rg["pubs"] = Rg["pub"].astype(int).astype(str)
H["rejected_pub"] |= {"gs_all": boot(Rg, "lc", ["m0", "d"], ["year"], lam=True), "gs_within_later_acceptance": boot(Rg, "lc", ["m0", "d"], ["year", "pubs"], lam=True)}
# ---- what each dimension allows (Theorem 3(i) with the sample's own S, V0, VD)
dims = ["soundness", "contribution", "presentation"]; PP = []; have = {}
for y in (2024, 2025):
    r = RL[y].dropna(subset=["rating0", "rating1"]).copy(); print(y, "columns:", list(r.columns)); have[y] = [s_ for s_ in dims if s_ + "0" in r.columns]
    if have[y]: g = r.groupby("id"); Pm = pd.DataFrame({s_: g[s_ + "0"].mean() for s_ in have[y]}); Pm.index.name = "id"; Pm = Pm.reset_index(); Pm["year"] = y; PP.append(Pm)
K = pd.concat(PP, ignore_index=True).set_index(["year", "id"]); years3 = [y for y in (2025, 2024) if len(have[y]) == 3]; print("editions with the three sub-scores at first look:", years3)
def allowed(df, ycol, reps=600, seed=21):
    df = df.dropna(subset=[ycol, "m0", "d"] + dims).reset_index(drop=True)
    def one(s):
        X = np.column_stack([np.ones(len(s))] + [s[x].values for x in dims]); a = np.linalg.lstsq(X, s.m0.values, rcond=None)[0][1:]; cov0 = np.array([np.cov(s[x].values, s.m0.values)[0, 1] for x in dims]); om = a * cov0 / (a @ cov0)
        bb = np.linalg.lstsq(X, s[ycol].values, rcond=None)[0][1:]; rho = bb / a; t = rho / (om @ rho); S = -np.cov(s.m0, s.d)[0, 1]; V0 = s.m0.var(); VD = s.d.var()
        lam_t = (S * (V0 - S) + t * V0 * (VD - S)) / (VD * (V0 - S) + t * S * (VD - S)); Z = np.column_stack([np.ones(len(s)), s.m0.values, s.d.values]); c = np.linalg.lstsq(Z, s[ycol].values, rcond=None)[0]
        return np.concatenate([t, lam_t, [c[2] / c[1], S, V0, VD]])
    pt = one(df); rng = np.random.default_rng(seed); bs = np.array([one(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(reps)]); q = lambda k: [round(float(pt[k]), 3)] + [round(float(x), 3) for x in np.percentile(bs[:, k], [2.5, 97.5])]
    return {"n": len(df), "relative_weight": {d_: q(k) for k, d_ in enumerate(dims)}, "value_if_only": {d_: q(3 + k) for k, d_ in enumerate(dims)}, "observed_value": q(6), "S": round(float(pt[7]), 4), "V0": round(float(pt[8]), 3), "VD": round(float(pt[9]), 3)}
A = ALL.join(K, on=["year", "id"]); A = A.merge(M[["year", "id", "pub"]], on=["year", "id"], how="left"); A["pubf"] = A["pub"].astype(float)
H["allowed"] = {}
for y in years3:
    H["allowed"][f"accepted_{y}_citations"] = allowed(A[(A.year == y) & (A.acc == 1)], "oa"); H["allowed"][f"rejected_{y}_citations"] = allowed(A[(A.year == y) & (A.acc == 0)], "oa"); H["allowed"][f"rejected_{y}_later"] = allowed(A[(A.year == y) & (A.acc == 0) & A.pubf.notna()], "pubf")
for k, v in H["allowed"].items(): print("allowed", k, "->", json.dumps(v))
# ---- profile at equal final score: first-look sub-scores of papers that gained a point; citation difference with those sub-scores held fixed
P = A[A.year.isin(years3)].dropna(subset=dims).copy(); YSB = ["year", "status", "b"]; H["profile"] = {"editions": years3}
for lab, sub in (("accepted", P[P.acc == 1]), ("rejected", P[P.acc == 0])):
    H["profile"][lab] = {"n": len(sub)} | {d_: boot(sub, d_, ["d"], YSB)["d"] for d_ in dims} | {"citations_equal_final": boot(sub, "oa", ["d"], YSB)["d"], "citations_equal_final_and_subscores": boot(sub, "oa", ["d"] + dims, YSB)}
    print("profile", lab, "->", json.dumps(H["profile"][lab]))
json.dump(H, open(os.path.join(C, "paper_numbers_cit_final_c.json"), "w"), indent=1, default=str)
print("saved")
