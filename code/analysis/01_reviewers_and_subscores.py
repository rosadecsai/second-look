"""Reviewers' accuracy at each stated confidence level, later acceptance of the papers not
accepted in 2024-2025, and the weights of the 2025 sub-scores for the panel, later
committees and readers (rejected papers).

Writes output/paper_numbers_v11_b.json.

This is the analysis code as it was run on 19 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import os, pickle, json
import numpy as np, pandas as pd
C = OUT
RL = load("rev_long.pkl"); M = load("audit_res4.pkl")["M"]
J = load("openalex_prelim_join.pkl"); j, t5 = J["j"], J["t5"]
def fmt(v): return str(int(v)) if float(v).is_integer() else str(v)
PP = []
for y in (2024, 2025):
    r = RL[y].dropna(subset=["rating0", "rating1"]).copy(); g = r.groupby("id")
    P = g.agg(n=("rating0", "size"), m0r=("rating0", "mean"), m1r=("rating1", "mean"), conf0=("confidence0", "mean")); P["tuple"] = g.rating0.apply(lambda s: ",".join(fmt(v) for v in sorted(s)))
    low = r.loc[g.rating0.idxmin(), ["id", "confidence0"]].set_index("id").confidence0; P["conf_low"] = low
    subs = [c[:-1] for c in r.columns if c.endswith("0") and c not in ("rating0", "confidence0")]
    for s_ in subs: P[s_] = g[s_ + "0"].mean()
    P["year"] = y; PP.append(P.reset_index())
PP = pd.concat(PP, ignore_index=True); PP["dr"] = PP.m1r - PP.m0r
print("papers with per-reviewer first and last ratings:", PP.groupby("year").size().to_dict(), "| distinct first-rating vectors:", PP.groupby("year").tuple.nunique().to_dict(), "| reviewers per paper:", PP.n.value_counts().sort_index().to_dict())
def gcode(df, cols): return pd.factorize(pd.MultiIndex.from_frame(df[cols].astype(str)))[0]
def within(df, ycol, xcols, gcols):
    g = gcode(df, gcols); ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float)
    dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
    X = np.column_stack([dm(df[c].values.astype(float)) for c in xcols]); yv = dm(df[ycol].values.astype(float)); b = np.linalg.lstsq(X, yv, rcond=None)[0]; return b, int((cnt[g] > 1).sum())
def bootw(df, ycol, xcols, gcols, reps=600, seed=21):
    df = df.dropna(subset=[ycol] + xcols).reset_index(drop=True); b, neff = within(df, ycol, xcols, gcols); rng = np.random.default_rng(seed); yrs = df.year.values; idx_by = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]
    bs = np.array([within(df.iloc[np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])], ycol, xcols, gcols)[0] for _ in range(reps)])
    return {c: [round(float(b[k]), 4)] + [round(float(x), 4) for x in np.percentile(bs[:, k], [2.5, 97.5])] for k, c in enumerate(xcols)} | {"n": len(df), "n_in_cells_with_company": neff}
K = PP.set_index(["year", "id"])
def attach(df): 
    out = df.join(K[["n", "m0r", "m1r", "dr", "tuple", "conf0", "conf_low"] + [c for c in K.columns if c in ("soundness", "contribution", "presentation", "correctness", "technical_novelty")]], on=["year", "id"]); return out[out.tuple.notna()].copy()
Mp = attach(M[(M.year.isin([2024, 2025]))]); jc = attach(j[j.year == 2024]); tc = attach(t5); cit = pd.concat([jc[["year", "id", "status", "m0", "d", "oa", "tuple", "conf0", "conf_low", "n"]], tc[["year", "id", "status", "m0", "d", "oa", "tuple", "conf0", "conf_low", "n"]]], ignore_index=True)
print("agreement of the two records of the first-look mean (later-acceptance sample): corr", round(float(np.corrcoef(Mp.m0, Mp.m0r)[0, 1]), 4), "| identical to 0.01:", round(100 * float((abs(Mp.m0 - Mp.m0r) < 0.01).mean()), 1), "% | revision identical:", round(100 * float((abs(Mp.d - Mp.dr) < 0.01).mean()), 1), "%")
T = {}
for name, df, ycol in (("later acceptance, not accepted 2024-2025", Mp, "pub"), ("citations OpenAlex, decided 2024-2025", cit, "oa"), ("citations Google Scholar, decided 2024", jc, "lc")):
    a = bootw(df, ycol, ["m0", "d"], ["year", "status"]); b = bootw(df, ycol, ["d"], ["year", "status", "tuple"]); c_ = bootw(df, ycol, ["d", "conf0", "conf_low"], ["year", "status", "tuple"])
    T[name] = {"baseline": a, "given_all_first_ratings": b, "plus_confidence": c_}
    print(f"\n{name}: n {a['n']}\n   first-look point {a['m0']} | revised point, only the mean held fixed {a['d']}\n   revised point, all first ratings held fixed {b['d']} (papers sharing their rating vector with another: {b['n_in_cells_with_company']})\n   same, also holding first confidences fixed {c_['d']}")
# ---- how accurate are reviewers at each stated confidence level? error = own first rating minus the mean final rating of the others
acc = []
for y in (2024, 2025):
    r = RL[y].dropna(subset=["rating0", "rating1", "confidence0"]).copy(); s = r.groupby("id").rating1.transform("sum"); n = r.groupby("id").rating1.transform("size"); r = r[n >= 3]; r["others"] = (s[r.index] - r.rating1) / (n[r.index] - 1)
    r["err"] = r.rating0 - r.others; r["changed"] = (r.rating1 != r.rating0).astype(float); r["year"] = y; acc.append(r[["year", "confidence0", "err", "changed"]])
acc = pd.concat(acc); tab = acc.groupby(["year", "confidence0"]).agg(n=("err", "size"), rmse=("err", lambda v: float(np.sqrt(np.mean(v ** 2)))), bias=("err", "mean"), revised=("changed", "mean")).round(3); print("\nerror of the first rating against the other reviewers' final mean, by stated confidence:"); print(tab.to_string())
T["accuracy_by_confidence"] = {f"{int(y)}_{int(c)}": {"n": int(r.n), "rmse": float(r.rmse), "revised": float(r.revised)} for (y, c), r in tab.iterrows()}
# ---- sub-scores: how do the panel, later committees and readers weigh the dimensions of the first look? (rejected papers, 2025 form: soundness, contribution, presentation)
def weights(df, ycols, xs, reps=600, seed=4):
    df = df.dropna(subset=ycols + xs + ["m0"]).reset_index(drop=True)
    def one(s):
        X = np.column_stack([np.ones(len(s))] + [s[x].values for x in xs]); a = np.linalg.lstsq(X, s.m0.values, rcond=None)[0][1:]
        cov0 = np.array([np.cov(s[x].values, s.m0.values)[0, 1] for x in xs]); om = a * cov0 / (a @ cov0); res = {"a": a, "omega": om}
        for yc in ycols:
            b = np.linalg.lstsq(X, s[yc].values, rcond=None)[0][1:]; rho = b / a; den = om @ rho; res[yc] = {"beta": b, "rho_rel": rho / den, "t_min": rho.min() / den, "t_max": rho.max() / den}
        return res
    pt = one(df); rng = np.random.default_rng(seed); bs = [one(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(reps)]
    q = lambda vals: [round(float(x), 3) for x in np.percentile(vals, [2.5, 97.5])]
    out = {"n": len(df), "dims": xs, "a": [round(float(v), 3) for v in pt["a"]], "omega": [round(float(v), 3) for v in pt["omega"]]}
    for yc in ycols:
        out[yc] = {"beta": [round(float(v), 4) for v in pt[yc]["beta"]], "relative_weight": [[round(float(pt[yc]["rho_rel"][k]), 3)] + q([b[yc]["rho_rel"][k] for b in bs]) for k in range(len(xs))],
                   "t_min": [round(float(pt[yc]["t_min"]), 3)] + q([b[yc]["t_min"] for b in bs]), "t_max": [round(float(pt[yc]["t_max"]), 3)] + q([b[yc]["t_max"] for b in bs])}
    return out
r25 = attach(t5[t5.status == "Reject"]).join(M.set_index(["year", "id"])[["pub"]], on=["year", "id"]); 
T["subscores_2025_rejected"] = weights(r25, ["pub", "oa"], ["soundness", "contribution", "presentation"])
a25 = attach(t5[t5.status != "Reject"]); T["subscores_2025_accepted"] = weights(a25, ["oa"], ["soundness", "contribution", "presentation"])
print("\nsub-score weights, rejected 2025:", json.dumps(T["subscores_2025_rejected"])); print("accepted 2025:", json.dumps(T["subscores_2025_accepted"]))
# observed values of a revised point in the same 2025 rejected papers
def lamb(df, ycol, reps=600, seed=8):
    df = df.dropna(subset=[ycol]).reset_index(drop=True)
    def one(s):
        X = np.column_stack([np.ones(len(s)), s.m0.values, s.d.values]); b = np.linalg.lstsq(X, s[ycol].values, rcond=None)[0]; return b[2] / b[1]
    rng = np.random.default_rng(seed); bs = [one(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(reps)]; return [round(float(one(df)), 3)] + [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])] + [len(df)]
T["lam_2025_rejected"] = {"pub": lamb(r25, "pub"), "oa": lamb(r25, "oa")}; print("value of a revised point, rejected 2025:", T["lam_2025_rejected"], "| S in that sample:", round(float(-np.cov(r25.m0, r25.d)[0, 1]), 4), "V0", round(float(r25.m0.var()), 3), "VD", round(float(r25.d.var()), 3))
json.dump(T, open(os.path.join(C, "paper_numbers_v11_b.json"), "w"), indent=1)
