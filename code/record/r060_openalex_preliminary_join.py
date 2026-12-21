# Record of the analysis, cell 60 of the notebook (2026-12-19 09:00 UTC+1).
# Preliminary join of OpenAlex counts to the ICLR papers.
# Reads: openalex_rows_pass2.pkl, audit_tab.pkl.  Writes: openalex_prelim_join.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

print("draft, citations:", json.dumps(num["cit_all"])[:600]); print("draft, by cohort:", json.dumps(num["cit_by_cohort"])[:400]); print("draft, pair:", json.dumps(num["pair"])[:700])
def fit(y, m0, d, g):
    ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); cnt[cnt == 0] = 1
    dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
    Y, A, B = dm(y), dm(m0), dm(d); saa, sbb, sab, say, sby = A @ A, B @ B, A @ B, A @ Y, B @ Y
    det = saa * sbb - sab * sab; b0 = (say * sbb - sby * sab) / det; bD = (sby * saa - say * sab) / det
    return b0, bD
def est(df, ycol, gcols, reps=1000, seed=11):
    df = df.dropna(subset=[ycol, "m0", "d"]); y, m0, d = df[ycol].values.astype(float), df.m0.values.astype(float), df.d.values.astype(float)
    g = pd.factorize(pd.MultiIndex.from_frame(df[gcols].astype(str)))[0]; b0, bD = fit(y, m0, d, g)
    rng = np.random.default_rng(seed); yrs = df.year.values; idx_by = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; L, T = [], []
    for _ in range(reps):
        ii = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by]); a, b = fit(y[ii], m0[ii], d[ii], g[ii]); L.append(b / a); T.append(b - a)
    q = lambda v: np.percentile(v, [2.5, 97.5])
    return {"n": len(df), "b0": round(b0, 4), "lam": round(bD / b0, 3), "lam_ci": [round(x, 3) for x in q(L)], "theta": round(bD - b0, 4), "theta_ci": [round(x, 4) for x in q(T)]}
Rk = R.set_index(["year", "id"])
S = V.reset_index()[["id", "year", "m0", "m1", "d", "status", "acc", "tier", "gs", "lc"]].copy()
j = S.join(Rk[["cited_sum", "cited_max", "found", "by", "abs_searched"]], on=["year", "id"])
print("joined:", len(j), "| without OpenAlex row:", int(j.found.isna().sum()), "| located:", round(100 * j.found.mean(), 1), "%")
j["oa"] = np.log1p(j.cited_sum.fillna(0)); j["oamax"] = np.log1p(j.cited_max.fillna(0)); j["dec"] = np.where(j.status == "Reject", "rej", "acc")
print("\nGoogle Scholar, June 2025 (replica), fixed effects cohort x status:", est(j, "lc", ["year", "status"]))
print("Google Scholar, fixed effects cohort x accepted/rejected:", est(j, "lc", ["year", "dec"]))
print("\nOpenAlex Dec 2026, same papers, not located = 0, cohort x accepted/rejected:", est(j, "oa", ["year", "dec"]))
print("OpenAlex, cohort x status:", est(j, "oa", ["year", "status"]))
print("OpenAlex, largest record instead of sum:", est(j, "oamax", ["year", "dec"]))
print("OpenAlex, located papers only:", est(j[j.found == True], "oa", ["year", "dec"]))
print("OpenAlex, leaving out papers not located and not yet searched by abstract:", est(j[(j.found == True) | (j.abs_searched == True)], "oa", ["year", "dec"]))
for y in (2021, 2022, 2023, 2024): print("  cohort", y, "GS:", {k: v for k, v in est(j[j.year == y], "lc", ["year", "dec"], reps=500).items() if k in ("n", "lam", "lam_ci")}, "| OpenAlex:", {k: v for k, v in est(j[j.year == y], "oa", ["year", "dec"], reps=500).items() if k in ("lam", "lam_ci")})
rj = j[j.status == "Reject"]; print("\nrejected only (the 8,600 of the pair): GS", est(rj, "lc", ["year"]), "\n   OpenAlex", est(rj, "oa", ["year"]), "\n   OpenAlex located only", est(rj[rj.found == True], "oa", ["year"]))
ac = j[j.status != "Reject"]; print("accepted only: GS", est(ac, "lc", ["year", "status"]), "\n   OpenAlex", est(ac, "oa", ["year", "status"]))
# the 2025 edition, which the draft could not use
t5 = TAB[2025].reset_index(); t5 = t5.rename(columns={t5.columns[0]: "id"}); t5 = t5[~t5.status.isin(["Withdraw", "Desk Reject"])].dropna(subset=["m0", "m1"]).copy(); t5["d"] = t5.m1 - t5.m0; t5["year"] = 2025
t5 = t5.join(Rk[["cited_sum", "found", "abs_searched"]], on=["year", "id"]); t5["oa"] = np.log1p(t5.cited_sum.fillna(0)); t5["dec"] = np.where(t5.status == "Reject", "rej", "acc")
print("\n2025 edition, OpenAlex:", est(t5, "oa", ["year", "dec"]), "| located", round(100 * t5.found.mean(), 1), "% | status", t5.status.value_counts().to_dict())
allc = pd.concat([j[["id", "year", "m0", "d", "status", "dec", "oa"]], t5[["id", "year", "m0", "d", "status", "dec", "oa"]]]); print("2021-2025 together, OpenAlex:", est(allc, "oa", ["year", "dec"]))
pickle.dump({"j": j, "t5": t5}, open(os.path.join(C, "openalex_prelim_join.pkl"), "wb"))
