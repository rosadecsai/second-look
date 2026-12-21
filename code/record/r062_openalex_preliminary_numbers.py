# Record of the analysis, cell 62 of the notebook (2026-12-19 09:22 UTC+1).
# Preliminary citation numbers with OpenAlex.
# Reads: openalex_prelim_join.pkl.  Writes: paper_numbers_oa.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
C = os.path.join(os.environ["CS_WORKDIR"], ".cache")
if "est" not in globals():
    def fit(y, m0, d, g):
        ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); cnt[cnt == 0] = 1
        dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
        Y, A, B = dm(y), dm(m0), dm(d); saa, sbb, sab, say, sby = A @ A, B @ B, A @ B, A @ Y, B @ Y
        det = saa * sbb - sab * sab; return (say * sbb - sby * sab) / det, (sby * saa - say * sab) / det
J = pickle.load(open(os.path.join(C, "openalex_prelim_join.pkl"), "rb")); j, t5 = J["j"], J["t5"]
num = json.load(open(os.path.join(C, "paper_numbers.json")))
def gcode(df, cols): return pd.factorize(pd.MultiIndex.from_frame(df[cols].astype(str)))[0]
def boot(df, ycols, gcols, reps=2000, seed=11, extra=None):
    """lambda and theta for each yardstick in ycols on the same resamples; returns estimates and percentile intervals"""
    df = df.dropna(subset=ycols + ["m0", "d"]).reset_index(drop=True); g = gcode(df, gcols); m0, d = df.m0.values.astype(float), df.d.values.astype(float)
    Y = [df[c].values.astype(float) for c in ycols]; pt = [fit(y, m0, d, g) for y in Y]
    rng = np.random.default_rng(seed); yrs = df.year.values; idx_by = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; L = [[] for _ in Y]; T = [[] for _ in Y]
    for _ in range(reps):
        ii = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])
        for k, y in enumerate(Y):
            a, b = fit(y[ii], m0[ii], d[ii], g[ii]); L[k].append(b / a); T[k].append(b - a)
    q = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
    out = {c: {"n": len(df), "b0": round(float(pt[k][0]), 4), "lam": [round(float(pt[k][1] / pt[k][0]), 4)] + q(L[k]), "theta": [round(float(pt[k][1] - pt[k][0]), 4)] + q(T[k])} for k, c in enumerate(ycols)}
    if len(ycols) == 2: out["diff"] = [round(float(pt[0][1] / pt[0][0] - pt[1][1] / pt[1][0]), 4)] + q(np.array(L[0]) - np.array(L[1]))
    return out
OA = {}
OA["cit_gs"] = boot(j, ["lc"], ["year", "status"])["lc"]; OA["cit_oa"] = boot(j, ["oa"], ["year", "status"])["oa"]
OA["cit_oa_located"] = boot(j[j.found == True], ["oa"], ["year", "status"])["oa"]
OA["cit_oa_2025"] = boot(t5, ["oa"], ["year", "status"])["oa"]; OA["cit_oa_2025_located"] = boot(t5[t5.found == True], ["oa"], ["year", "status"])["oa"]
allc = pd.concat([j[["id", "year", "m0", "d", "status", "oa"]], t5[["id", "year", "m0", "d", "status", "oa"]]], ignore_index=True); OA["cit_oa_all"] = boot(allc, ["oa"], ["year", "status"])["oa"]
OA["cit_oa_by_cohort"] = {int(y): boot(allc[allc.year == y], ["oa"], ["year", "status"], reps=1000)["oa"]["lam"] for y in sorted(allc.year.unique())}
# the pair on the same rejected papers: later acceptance against citations, both sources
M = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb"))["M"]; rj = j[j.status == "Reject"].join(M.set_index(["year", "id"])[["pub"]], on=["year", "id"])
print("rejected in the pair:", len(rj), "| with later-acceptance flag:", int(rj["pub"].notna().sum()), "| later accepted:", round(100 * rj["pub"].mean(), 1), "%")
OA["pair_gs"] = boot(rj, ["pub", "lc"], ["year"]); OA["pair_oa"] = boot(rj, ["pub", "oa"], ["year"])
# same-final-score test in bins of a quarter point (no linearity)
def binned(df, ycol, reps=1000, seed=5):
    df = df.dropna(subset=[ycol]).reset_index(drop=True); g = gcode(df.assign(b=np.round(df.m1 / 0.25).astype(int)), ["year", "status", "b"]); y, d = df[ycol].values.astype(float), df.d.values.astype(float)
    def one(ii):
        gg = pd.factorize(g[ii])[0]; ng = gg.max() + 1; cnt = np.bincount(gg, minlength=ng); dm = lambda x: x - (np.bincount(gg, weights=x, minlength=ng) / cnt)[gg]; Y, D = dm(y[ii]), dm(d[ii]); return (D @ Y) / (D @ D)
    rng = np.random.default_rng(seed); yrs = df.year.values; idx_by = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]
    bs = [one(np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])) for _ in range(reps)]
    return [round(float(one(np.arange(len(df)))), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]
j["m1"] = j.m0 + j.d; t5["m1"] = t5.m0 + t5.d
OA["bin_gs"] = binned(j, "lc"); OA["bin_oa"] = binned(j, "oa"); OA["bin_oa_2025"] = binned(t5, "oa")
# coverage and agreement in the analysis samples
cov = lambda df: {"accepted": round(100 * df[df.status != "Reject"].found.mean(), 1), "rejected": round(100 * df[df.status == "Reject"].found.mean(), 1), "all": round(100 * df.found.mean(), 1)}
OA["located_2021_2024"] = cov(j); OA["located_2025"] = cov(t5)
OA["by_abstract"] = {"2021_2024": int((j.by == "abstract").sum()), "2025": int(((t5.found == True) & t5.id.isin(pickle.load(open(os.path.join(C, "openalex_rows_pass2.pkl"), "rb")).query("by == 'abstract' and year == 2025").id)).sum())}
OA["spearman_gs_oa"] = {"all_not_located_zero": round(float(spearmanr(j.oa, j.lc)[0]), 3), "accepted": round(float(spearmanr(j[j.status != "Reject"].oa, j[j.status != "Reject"].lc)[0]), 3), "rejected": round(float(spearmanr(j[j.status == "Reject"].oa, j[j.status == "Reject"].lc)[0]), 3), "located": round(float(spearmanr(j[j.found == True].oa, j[j.found == True].lc)[0]), 3)}
hi = j[(j.status == "Reject") & (j.gs >= 20)]; OA["rejected_gs20_located"] = [int(len(hi)), round(100 * hi.found.mean(), 1)]
ab, ti = j[j.by == "abstract"], j[j.by == "title"]; OA["retitled_check"] = {"n_abstract": len(ab), "median_gs_abstract": float(ab.gs.median()), "median_oa_abstract": float(ab.cited_sum.median()), "share_oa_at_least_double_gs_abstract": round(100 * float((ab.cited_sum >= 2 * ab.gs.clip(lower=1)).mean()), 1), "n_title": len(ti), "median_gs_title": float(ti.gs.median()), "median_oa_title": float(ti.cited_sum.median()), "share_oa_at_least_double_gs_title": round(100 * float((ti.cited_sum >= 2 * ti.gs.clip(lower=1)).mean()), 1)}
OA["medians_oa"] = {"accepted_2021": float(j[(j.year == 2021) & (j.status != "Reject")].cited_sum.fillna(0).median()), "accepted_2024": float(j[(j.year == 2024) & (j.status != "Reject")].cited_sum.fillna(0).median()), "accepted_2025": float(t5[t5.status != "Reject"].cited_sum.fillna(0).median()), "rejected_2025": float(t5[t5.status == "Reject"].cited_sum.fillna(0).median())}
OA["n"] = {"j": len(j), "t5": len(t5), "all": len(allc), "t5_accepted": int((t5.status != "Reject").sum()), "t5_rejected": int((t5.status == "Reject").sum())}
json.dump(OA, open(os.path.join(C, "paper_numbers_oa.json"), "w"), indent=1)
for k, v in OA.items(): print(k, "->", json.dumps(v))
print("draft values for reference: cit_all lam", [round(x, 3) for x in num["cit_all"]["lam"]], "| pair lam_pub", [round(x, 3) for x in num["pair"]["lam_pub"]], "lam_cit", [round(x, 3) for x in num["pair"]["lam_cit"]], "diff", [round(x, 3) for x in num["pair"]["diff"]], "| binned", num["cit_theta_bins"])
