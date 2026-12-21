# Record of the analysis, cell 85 of the notebook (2026-12-20 01:18 UTC+1).
# Final OpenAlex match and joined data; first citation numbers of the final data.
# Reads: openalex_state.json, audit_tab.pkl, audit_res4.pkl.  Writes: openalex_final_join.pkl, paper_numbers_cit_final.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, json, collections
import numpy as np, pandas as pd
from scipy.stats import spearmanr
C = os.path.join(os.environ["CS_WORKDIR"], ".cache")
exec(open(os.path.join(C, "openalex_job.py")).read())
P = json.load(open(PLAN)); st = load_state(); papers = P["papers"]; dec = [p for p in papers if p["group"] in ("accepted", "rejected")]
print("queue left:", len(st["queue"]), "| calls by day:", st["calls_by_day"], "| phrases cut at 100 works:", len(st["unresolved"]), "| refused batches:", len(st["bad"]))
rows = match_all(dec, st); R = pd.DataFrame(rows); R["gs"] = [p["gs"] for p in dec]; R["title"] = [p["title"] for p in dec]
R["found"] = R.n_works > 0; R["by"] = np.where(~R.found, "not found", np.where(R.how.str.contains("abstract"), "abstract", "title"))
searched2 = {ph for b in st["done"] if b["kind"] == "abstract" for ph in b["phrases"]}; R["abs_searched"] = [bool(p["aphrases"]) and all(ph in searched2 for ph in p["aphrases"]) for p in dec]
pickle.dump(R, open(os.path.join(C, "openalex_rows_final.pkl"), "wb")); R2 = pickle.load(open(os.path.join(C, "openalex_rows_pass2.pkl"), "rb"))
print("decided papers:", len(R), "| located:", int(R.found.sum()), "(before the last batch:", int(R2.found.sum()), ") | not located and never searched by abstract:", int(((~R.found) & (~R.abs_searched)).sum()), "| of them without abstract phrases:", sum((not p["aphrases"]) for p, f, a in zip(dec, R.found, R.abs_searched) if (not f and not a)))
print(pd.crosstab(R.group, R.by, normalize="index").mul(100).round(1).to_string()); t = pd.crosstab([R.group, R.year], R.by, normalize="index").mul(100).round(1); t["n"] = R.groupby(["group", "year"]).size(); print(t.to_string())
new = R[R.found & ~R2.found.values]; print("located in the last batch:", len(new), "| by group:", new.group.value_counts().to_dict(), "| with at least one OpenAlex citation:", int((new.cited_sum > 0).sum()), "| median citations:", float(new.cited_sum.median()), "| by year:", new.year.value_counts().sort_index().to_dict())
A4 = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb")); V, M = A4["V"], A4["M"]; TAB = pickle.load(open(os.path.join(C, "audit_tab.pkl"), "rb"))["TAB"]; Rk = R.set_index(["year", "id"])
j = V.reset_index()[["id", "year", "m0", "m1", "d", "status", "acc", "tier", "gs", "lc"]].copy().join(Rk[["cited_sum", "cited_max", "found", "by", "abs_searched"]], on=["year", "id"])
j["oa"] = np.log1p(j.cited_sum.fillna(0)); j["oamax"] = np.log1p(j.cited_max.fillna(0)); j["dec"] = np.where(j.status == "Reject", "rej", "acc")
t5 = TAB[2025].reset_index(); t5 = t5.rename(columns={t5.columns[0]: "id"}); t5 = t5[~t5.status.isin(["Withdraw", "Desk Reject"])].dropna(subset=["m0", "m1"]).copy(); t5["d"] = t5.m1 - t5.m0; t5["year"] = 2025
t5 = t5.join(Rk[["cited_sum", "cited_max", "found", "by", "abs_searched"]], on=["year", "id"]); t5["oa"] = np.log1p(t5.cited_sum.fillna(0)); t5["dec"] = np.where(t5.status == "Reject", "rej", "acc")
pickle.dump({"j": j, "t5": t5}, open(os.path.join(C, "openalex_final_join.pkl"), "wb")); J0 = pickle.load(open(os.path.join(C, "openalex_prelim_join.pkl"), "rb"))
print("joined: 2021-2024", len(j), "located", int(j.found.sum()), "(provisional", int(J0["j"].found.sum()), ") | 2025", len(t5), "located", int(t5.found.sum()), "(provisional", int(J0["t5"].found.sum()), ")")
def gcode(df, cols): return pd.factorize(pd.MultiIndex.from_frame(df[cols].astype(str)))[0]
def fit(y, m0, d, g):
    ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); cnt[cnt == 0] = 1; dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
    Y, A, B = dm(y), dm(m0), dm(d); saa, sbb, sab, say, sby = A @ A, B @ B, A @ B, A @ Y, B @ Y; det = saa * sbb - sab * sab; return (say * sbb - sby * sab) / det, (sby * saa - say * sab) / det
def boot(df, ycols, gcols, reps=1000, seed=11):
    one_y = isinstance(ycols, str); ycols = [ycols] if one_y else ycols
    df = df.dropna(subset=ycols + ["m0", "d"]).reset_index(drop=True); g = gcode(df, gcols); m0, d = df.m0.values.astype(float), df.d.values.astype(float); Y = [df[c].values.astype(float) for c in ycols]; pt = [fit(y, m0, d, g) for y in Y]
    rng = np.random.default_rng(seed); yrs = df.year.values; ix = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; S = [[] for _ in Y]
    for _ in range(reps):
        ii = np.concatenate([rng.choice(i, len(i)) for i in ix])
        for k, y in enumerate(Y): S[k].append(fit(y[ii], m0[ii], d[ii], g[ii]))
    q = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]; out = {}
    for k, c in enumerate(ycols):
        s = np.array(S[k]); out[c] = {"n": len(df), "b0": [round(float(pt[k][0]), 4)] + q(s[:, 0]), "bD": [round(float(pt[k][1]), 4)] + q(s[:, 1]), "lam": [round(float(pt[k][1] / pt[k][0]), 4)] + q(s[:, 1] / s[:, 0]), "theta": [round(float(pt[k][1] - pt[k][0]), 4)] + q(s[:, 1] - s[:, 0])}
    if len(ycols) == 2: a, b = np.array(S[0]), np.array(S[1]); out["diff"] = [round(float(pt[0][1] / pt[0][0] - pt[1][1] / pt[1][0]), 4)] + q(a[:, 1] / a[:, 0] - b[:, 1] / b[:, 0])
    return out[ycols[0]] if one_y else out
def binned(df, ycol, gcols, reps=1000, seed=5, width=0.25):
    df = df.dropna(subset=[ycol]).reset_index(drop=True); g = gcode(df.assign(b=np.round((df.m0 + df.d) / width).astype(int)), gcols + ["b"]); y, d = df[ycol].values.astype(float), df.d.values.astype(float)
    def one(ii):
        gg = pd.factorize(g[ii])[0]; ng = gg.max() + 1; cnt = np.bincount(gg, minlength=ng); dm = lambda x: x - (np.bincount(gg, weights=x, minlength=ng) / cnt)[gg]; Y, D = dm(y[ii]), dm(d[ii]); return (D @ Y) / (D @ D)
    rng = np.random.default_rng(seed); yrs = df.year.values; ix = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; bs = [one(np.concatenate([rng.choice(i, len(i)) for i in ix])) for _ in range(reps)]
    return [round(float(one(np.arange(len(df)))), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])] + [len(df)]
F = {}; YS = ["year", "status"]
cov = lambda df: {"accepted": round(100 * df[df.status != "Reject"].found.mean(), 1), "rejected": round(100 * df[df.status == "Reject"].found.mean(), 1), "all": round(100 * df.found.mean(), 1)}
hi = j[(j.status == "Reject") & (j.gs >= 20)]; ab, ti = j[j.by == "abstract"], j[j.by == "title"]; lowgs = j[(j.status == "Reject") & (j.found != True)]
F["coverage"] = {"located_2021_2024": cov(j), "located_2025": cov(t5), "by_abstract_2021_2024": int((j.by == "abstract").sum()), "by_abstract_2025": int((t5.by == "abstract").sum()), "located_n_2021_2024": int(j.found.sum()), "located_n_2025": int(t5.found.sum()),
                 "rejected_gs20": [int(len(hi)), round(100 * hi.found.mean(), 1)], "not_located_rejected_gs_under5_share": round(100 * float((lowgs.gs < 5).mean()), 1), "not_located_rejected_share": round(100 * float((j[j.status == "Reject"].found != True).mean()), 1),
                 "spearman": {"all": round(float(spearmanr(j.oa, j.lc)[0]), 3), "accepted": round(float(spearmanr(j[j.status != "Reject"].oa, j[j.status != "Reject"].lc)[0]), 3), "rejected": round(float(spearmanr(j[j.status == "Reject"].oa, j[j.status == "Reject"].lc)[0]), 3), "located": round(float(spearmanr(j[j.found == True].oa, j[j.found == True].lc)[0]), 3)},
                 "retitled": {"n_abstract": len(ab), "median_gs_abstract": float(ab.gs.median()), "median_oa_abstract": float(ab.cited_sum.median()), "n_title": len(ti), "median_gs_title": float(ti.gs.median()), "median_oa_title": float(ti.cited_sum.median())},
                 "medians_oa": {"accepted_2021": float(j[(j.year == 2021) & (j.status != "Reject")].cited_sum.fillna(0).median()), "accepted_2024": float(j[(j.year == 2024) & (j.status != "Reject")].cited_sum.fillna(0).median()), "accepted_2025": float(t5[t5.status != "Reject"].cited_sum.fillna(0).median()), "rejected_2025": float(t5[t5.status == "Reject"].cited_sum.fillna(0).median())},
                 "zeros": {"gs_rejected": round(100 * float((j[j.status == "Reject"].gs == 0).mean()), 1), "oa_rejected": round(100 * float((j[j.status == "Reject"].cited_sum.fillna(0) == 0).mean()), 1), "gs_accepted": round(100 * float((j[j.status != "Reject"].gs == 0).mean()), 1), "oa_accepted": round(100 * float((j[j.status != "Reject"].cited_sum.fillna(0) == 0).mean()), 1)}}
print("coverage ->", json.dumps(F["coverage"]))
cols = ["id", "year", "m0", "d", "status", "oa", "found", "cited_sum"]; ALL = pd.concat([j[cols], t5[cols]], ignore_index=True); ALL["acc"] = (ALL.status != "Reject").astype(int); ALL["m1"] = ALL.m0 + ALL.d
F["cit_gs"] = boot(j, "lc", YS, 2000); F["cit_oa"] = boot(j, "oa", YS, 2000); F["cit_oa_located"] = boot(j[j.found == True], "oa", YS); F["cit_oa_2025"] = boot(t5, "oa", YS, 2000); F["cit_oa_2025_located"] = boot(t5[t5.found == True], "oa", YS); F["cit_oa_all"] = boot(ALL, "oa", YS, 2000)
F["cit_oa_by_cohort"] = {int(y): boot(ALL[ALL.year == y], "oa", YS)["lam"] for y in sorted(ALL.year.unique())}
rj = j[j.status == "Reject"].join(M.set_index(["year", "id"])[["pub"]], on=["year", "id"]); F["pair_gs"] = boot(rj, ["pub", "lc"], ["year"], 2000); F["pair_oa"] = boot(rj, ["pub", "oa"], ["year"], 2000)
F["bin"] = {"gs": binned(j, "lc", YS), "oa": binned(j, "oa", YS), "oa_2025": binned(t5, "oa", YS), "oa_all": binned(ALL, "oa", YS), "oa_accepted_all": binned(ALL[ALL.acc == 1], "oa", YS), "oa_rejected_all": binned(ALL[ALL.acc == 0], "oa", ["year"]), "gs_accepted": binned(j[j.status != "Reject"], "lc", YS), "gs_rejected": binned(j[j.status == "Reject"], "lc", ["year"])}
for k in ("cit_gs", "cit_oa", "cit_oa_located", "cit_oa_2025", "cit_oa_2025_located", "cit_oa_all"): print(k, "->", json.dumps(F[k]))
print("by cohort ->", json.dumps(F["cit_oa_by_cohort"])); print("pair GS ->", json.dumps(F["pair_gs"])); print("pair OA ->", json.dumps(F["pair_oa"])); print("binned ->", json.dumps(F["bin"]))
# ---- by decision, and far from the bar (bins of the final score by the share accepted among all decided papers of the edition)
TALL = pd.concat([t.reset_index().rename(columns={t.reset_index().columns[0]: "id"}).assign(year=y) for y, t in TAB.items()], ignore_index=True); TD = TALL[~TALL.status.isin(["Withdraw", "Desk Reject"])].dropna(subset=["m1"]).copy(); TD["b"] = np.round(TD.m1 / 0.25).astype(int)
pa = TD.groupby(["year", "b"]).status.apply(lambda s: (s != "Reject").mean()); far_key = set(pa[pa < 0.05].index); safe_key = set(pa[pa >= 0.95].index)
inkey = lambda df, key: np.array([(y, int(round(m / 0.25))) in key for y, m in zip(df.year, df.m0 + df.d)])
A, Rj = ALL[ALL.acc == 1], ALL[ALL.acc == 0]; jA, jR = j[j.status != "Reject"], j[j.status == "Reject"]; safe = A[inkey(A, safe_key)]; far = Rj[inkey(Rj, far_key)]; farj = jR[inkey(jR, far_key)]; far5 = far[far.year == 2025]
print("\nfar above the bar: lowest final score by edition", {int(y): min(b for (yy, b) in safe_key if yy == y) * 0.25 for y in sorted({k[0] for k in safe_key})}, "| n", len(safe), "of", len(A), "accepted | far below: highest final score", {int(y): max(b for (yy, b) in far_key if yy == y) * 0.25 for y in sorted({k[0] for k in far_key})}, "| n", len(far), "of", len(Rj), "rejected")
F["by_decision"] = {"accepted_oa": boot(A, "oa", YS, 2000), "rejected_oa": boot(Rj, "oa", ["year"], 2000), "accepted_gs": boot(jA, "lc", YS, 2000), "rejected_gs": boot(jR, "lc", ["year"], 2000), "accepted_oa_2021_2024": boot(A[A.year <= 2024], "oa", YS), "accepted_oa_located": boot(A[A.found == True], "oa", YS),
                    "safe_accepted_oa": boot(safe, "oa", YS), "safe_bin": binned(safe, "oa", YS), "poster_oa": boot(A[A.status == "Poster"], "oa", ["year"]), "above_poster_oa": boot(A[A.status != "Poster"], "oa", YS),
                    "accepted_by_edition": {int(y): boot(A[A.year == y], "oa", YS)["lam"] for y in sorted(A.year.unique())}, "rejected_by_edition": {int(y): boot(Rj[Rj.year == y], "oa", ["year"])["lam"] for y in sorted(Rj.year.unique())}}
F["far"] = {"cit_gs": boot(farj, "lc", ["year"]), "cit_oa": boot(farj, "oa", ["year"]), "cit_oa_2025": boot(far5, "oa", ["year"]), "cit_oa_2021_2025": boot(far, "oa", ["year"]), "bin_gs": binned(farj, "lc", ["year"]), "bin_oa": binned(farj, "oa", ["year"]), "bin_oa_2021_2025": binned(far, "oa", ["year"])}
for k, v in F["by_decision"].items(): print(k, "->", json.dumps(v))
for k, v in F["far"].items(): print("far", k, "->", json.dumps(v))
json.dump(F, open(os.path.join(C, "paper_numbers_cit_final.json"), "w"), indent=1)
