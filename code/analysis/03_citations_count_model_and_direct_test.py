"""Citations (OpenAlex): count model at equal final score, the direct test with all first
ratings held fixed (2024-2025), Cai and Wang's design on this record (accepted papers of
ICLR 2024), and the sub-score weights of the 2025 form.

Writes output/paper_numbers_cit_final_b.json.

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
    df["acc"] = (df.status != "Reject").astype(int); df["m1"] = df.m0 + df.d; df["up"] = (df.d > 1e-9).astype(float); df["amt"] = df.d.clip(lower=0); df["oa_n"] = df.cited_sum.fillna(0).astype(float)
    df["fin"] = df.m1.round(2).astype(str); df["ini"] = df.m0.round(2).astype(str); df["b"] = np.round(df.m1 / 0.25).astype(int); df["cited"] = (df.oa_n > 0).astype(float)
j["gs_n"] = j.gs.astype(float)
cols = ["id", "year", "status", "acc", "m0", "d", "m1", "up", "amt", "oa", "oa_n", "fin", "ini", "b", "cited"]; ALL = pd.concat([j[cols], t5[cols]], ignore_index=True)
def gcode(df, cs): return pd.factorize(pd.MultiIndex.from_frame(df[cs].astype(str)))[0]
def ols(y, X, g):
    ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
    return np.linalg.lstsq(np.column_stack([dm(X[:, k]) for k in range(X.shape[1])]), dm(y), rcond=None)[0]
def cpois(y, X, g):   # Poisson with a constant per group, group constants concentrated out
    ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); keep = tot[g] > 0; y, X, g = y[keep], X[keep], pd.factorize(g[keep])[0]; ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); b = np.zeros(X.shape[1])
    for _ in range(60):
        e = np.exp(np.clip(X @ b, -30, 30)); mu = tot[g] * e / np.bincount(g, weights=e, minlength=ng)[g]; Xm = X * mu[:, None]
        S = np.column_stack([np.bincount(g, weights=Xm[:, k], minlength=ng) for k in range(X.shape[1])]); H = X.T @ Xm - (S / tot[:, None]).T @ S
        try: step = np.linalg.solve(H, X.T @ (y - mu))
        except np.linalg.LinAlgError: return np.full(X.shape[1], np.nan)
        b = b + step
        if np.max(np.abs(step)) < 1e-9: break
    return b
def est(df, ycol, xcols, gcols, kind, reps=500, seed=7, ratio=False):
    df = df.dropna(subset=[ycol] + xcols).reset_index(drop=True); f = cpois if kind == "poisson" else ols
    def one(s): return f(s[ycol].values.astype(float), s[xcols].values.astype(float), gcode(s, gcols))
    b = one(df); rng = np.random.default_rng(seed); yrs = df.year.values; ix = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]
    bs = np.array([one(df.iloc[np.concatenate([rng.choice(i, len(i)) for i in ix])]) for _ in range(reps)]); q = lambda v: [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]
    out = {c: [round(float(b[k]), 4)] + q(bs[:, k]) for k, c in enumerate(xcols)} | {"n": len(df)}
    if ratio: out["ratio"] = [round(float(b[1] / b[0]), 3)] + q(bs[:, 1] / bs[:, 0])
    return out
G = {}; YSB = ["year", "status", "b"]; YS = ["year", "status"]
# ---- count model at equal final score, and the two margins
G["poisson_equal_final"] = {"gs": est(j, "gs_n", ["d"], YSB, "poisson"), "oa": est(j, "oa_n", ["d"], YSB, "poisson"), "oa_2025": est(t5, "oa_n", ["d"], YSB, "poisson"), "oa_all": est(ALL, "oa_n", ["d"], YSB, "poisson"),
                            "oa_accepted_all": est(ALL[ALL.acc == 1], "oa_n", ["d"], YSB, "poisson"), "oa_rejected_all": est(ALL[ALL.acc == 0], "oa_n", ["d"], YSB, "poisson")}
G["poisson_ratio"] = {"gs": est(j, "gs_n", ["m0", "d"], YS, "poisson", ratio=True), "oa": est(j, "oa_n", ["m0", "d"], YS, "poisson", ratio=True), "oa_2025": est(t5, "oa_n", ["m0", "d"], YS, "poisson", ratio=True),
                      "oa_accepted_all": est(ALL[ALL.acc == 1], "oa_n", ["m0", "d"], YS, "poisson", ratio=True), "oa_rejected_all": est(ALL[ALL.acc == 0], "oa_n", ["m0", "d"], YS, "poisson", ratio=True)}
cited = j[j.oa_n > 0].assign(lo=lambda x: np.log(x.oa_n)); G["margins"] = {"cited_at_all": est(j, "cited", ["d"], YSB, "ols"), "log_if_cited": est(cited, "lo", ["d"], YSB, "ols")}
for k in ("poisson_equal_final", "poisson_ratio", "margins"): print(k, "->", json.dumps(G[k]))
# ---- direct test: all first ratings held fixed (2024-2025)
def fmt(v): return str(int(v)) if float(v).is_integer() else str(v)
PP = []
for y in (2024, 2025):
    r = RL[y].dropna(subset=["rating0", "rating1"]).copy(); g = r.groupby("id"); Pm = g.agg(n=("rating0", "size")); Pm["tuple"] = g.rating0.apply(lambda s: ",".join(fmt(v) for v in sorted(s)))
    for s_ in [c[:-1] for c in r.columns if c.endswith("0") and c not in ("rating0", "confidence0")]: Pm[s_] = g[s_ + "0"].mean()
    Pm["year"] = y; PP.append(Pm.reset_index())
K = pd.concat(PP, ignore_index=True).set_index(["year", "id"]); D = ALL[ALL.year.isin([2024, 2025])].join(K[["tuple"]], on=["year", "id"]); D = D[D.tuple.notna()]; YST = ["year", "status", "tuple"]
j24 = j[j.year == 2024].join(K[["tuple"]], on=["year", "id"]); j24 = j24[j24.tuple.notna()]
G["direct"] = {"baseline": est(D, "oa", ["m0", "d"], YS, "ols"), "pooled_log": est(D, "oa", ["d"], YST, "ols"), "accepted_log": est(D[D.acc == 1], "oa", ["d"], YST, "ols"), "rejected_log": est(D[D.acc == 0], "oa", ["d"], YST, "ols"),
               "pooled_poisson": est(D, "oa_n", ["d"], YST, "poisson"), "accepted_poisson": est(D[D.acc == 1], "oa_n", ["d"], YST, "poisson"), "rejected_poisson": est(D[D.acc == 0], "oa_n", ["d"], YST, "poisson"),
               "gs_2024_log": est(j24, "lc", ["d"], YST, "ols"), "gs_2024_accepted_log": est(j24[j24.acc == 1], "lc", ["d"], YST, "ols"), "gs_2024_rejected_log": est(j24[j24.acc == 0], "lc", ["d"], YST, "ols")}
for k, v in G["direct"].items(): print("direct", k, "->", json.dumps(v))
# ---- Cai & Wang's design on our record: accepted ICLR 2024, a constant for each final (or initial) mean score
A24 = j[(j.year == 2024) & (j.acc == 1)]; G["cw"] = {"n": len(A24), "share_raise": round(100 * float(A24.up.mean()), 2), "mean_raise": round(float(A24.amt[A24.up == 1].mean()), 3), "mean_gs": round(float(A24.gs_n.mean()), 1), "mean_gs_raised": round(float(A24.gs_n[A24.up == 1].mean()), 1), "mean_gs_not": round(float(A24.gs_n[A24.up == 0].mean()), 1)}
for src, yn, yl in (("gs", "gs_n", "lc"), ("oa", "oa_n", "oa")):
    for fe, lab in ((["fin"], "final"), (["ini"], "initial")):
        G["cw"][f"{src}_{lab}"] = {"poisson_any": est(A24, yn, ["up"], fe, "poisson")["up"], "poisson_per_point": est(A24, yn, ["amt"], fe, "poisson")["amt"], "log_any": est(A24, yl, ["up"], fe, "ols")["up"], "log_per_point": est(A24, yl, ["amt"], fe, "ols")["amt"]}
Aall = ALL[ALL.acc == 1]; G["cw"]["accepted_all_oa"] = {"final_log_per_point": est(Aall, "oa", ["amt"], ["year", "status", "fin"], "ols")["amt"], "initial_log_per_point": est(Aall, "oa", ["amt"], ["year", "status", "ini"], "ols")["amt"], "final_poisson_per_point": est(Aall, "oa_n", ["amt"], ["year", "status", "fin"], "poisson")["amt"], "initial_poisson_per_point": est(Aall, "oa_n", ["amt"], ["year", "status", "ini"], "poisson")["amt"], "share_raise": round(100 * float(Aall.up.mean()), 1)}
print("cw ->", json.dumps(G["cw"]))
# ---- sub-score weights (2025 form): panel, later committees, readers
def weights(df, ycols, xs, reps=600, seed=4):
    df = df.dropna(subset=ycols + xs + ["m0"]).reset_index(drop=True)
    def one(s):
        X = np.column_stack([np.ones(len(s))] + [s[x].values for x in xs]); a = np.linalg.lstsq(X, s.m0.values, rcond=None)[0][1:]; cov0 = np.array([np.cov(s[x].values, s.m0.values)[0, 1] for x in xs]); om = a * cov0 / (a @ cov0); res = {"a": a, "omega": om}
        for yc in ycols:
            bb = np.linalg.lstsq(X, s[yc].values, rcond=None)[0][1:]; rho = bb / a; den = om @ rho; res[yc] = {"rho_rel": rho / den, "t_min": rho.min() / den, "t_max": rho.max() / den}
        return res
    pt = one(df); rng = np.random.default_rng(seed); bs = [one(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(reps)]; q = lambda vals: [round(float(x), 3) for x in np.percentile(vals, [2.5, 97.5])]
    out = {"n": len(df), "dims": xs, "a": [round(float(v), 3) for v in pt["a"]], "omega": [round(float(v), 3) for v in pt["omega"]]}
    for yc in ycols: out[yc] = {"relative_weight": [[round(float(pt[yc]["rho_rel"][k]), 3)] + q([b_[yc]["rho_rel"][k] for b_ in bs]) for k in range(len(xs))], "t_min": round(float(pt[yc]["t_min"]), 3), "t_max": round(float(pt[yc]["t_max"]), 3)}
    return out
def lamb(df, ycol, reps=1000, seed=8):
    df = df.dropna(subset=[ycol]).reset_index(drop=True)
    def one(s): X = np.column_stack([np.ones(len(s)), s.m0.values, s.d.values]); bb = np.linalg.lstsq(X, s[ycol].values, rcond=None)[0]; return bb[2] / bb[1]
    rng = np.random.default_rng(seed); bs = [one(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(reps)]; return [round(float(one(df)), 3)] + [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])] + [len(df)]
dims = ["soundness", "contribution", "presentation"]; t5k = t5.join(K[dims], on=["year", "id"]); r25 = t5k[t5k.status == "Reject"].join(M.set_index(["year", "id"])[["pub"]], on=["year", "id"]); a25 = t5k[t5k.status != "Reject"]
mom = lambda df: {"S": round(float(-np.cov(df.m0, df.d)[0, 1]), 4), "V0": round(float(df.m0.var()), 3), "VD": round(float(df.d.var()), 3)}
G["subscores"] = {"rejected_2025": weights(r25, ["pub", "oa"], dims), "accepted_2025": weights(a25, ["oa"], dims), "lam_rejected_2025": {"pub": lamb(r25, "pub"), "oa": lamb(r25, "oa")}, "lam_accepted_2025": {"oa": lamb(a25, "oa")}, "moments_rejected": mom(r25), "moments_accepted": mom(a25)}
print("subscores ->", json.dumps(G["subscores"]))
json.dump(G, open(os.path.join(C, "paper_numbers_cit_final_b.json"), "w"), indent=1)
