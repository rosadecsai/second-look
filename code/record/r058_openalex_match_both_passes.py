# Record of the analysis, cell 58 of the notebook (2026-12-19 08:30 UTC+1).
# Match both passes; check of the matches.
# Reads: openalex_state.json.  Writes: openalex_rows_pass2.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

from scipy.stats import spearmanr
st = load_state(); rows = match_all(dec, st); R = pd.DataFrame(rows); R["gs"] = [p["gs"] for p in dec]; R["title"] = [p["title"] for p in dec]
R["found"] = R.n_works > 0; R["by"] = np.where(~R.found, "not found", np.where(R.how.str.contains("abstract"), "abstract", "title"))
searched2 = {ph for b in st["done"] if b["kind"] == "abstract" for ph in b["phrases"]}
R["abs_searched"] = [bool(p["aphrases"]) and all(ph in searched2 for ph in p["aphrases"]) for p in dec]
pickle.dump(R, open(os.path.join(C, "openalex_rows_pass2.pkl"), "wb"))
print("decided papers:", len(R), "| searched by abstract so far:", int((R.abs_searched).sum()), "| still to search by abstract:", int(((~R.found) & (~R.abs_searched)).sum()))
t = pd.crosstab([R.group, R.year], R.by, normalize="index").mul(100).round(1); t["n"] = R.groupby(["group", "year"]).size(); print(t.to_string())
print("overall by group (%):"); print(pd.crosstab(R.group, R.by, normalize="index").mul(100).round(1).to_string())
ab = R[R.abs_searched]; print("\nof the papers searched by abstract, located:", {g: f"{100 * x.mean():.1f}% of {len(x)}" for g, x in ab.groupby("group")["found"]})
# control of abstract matches: how alike are the old and the new title
A = R[R.by == "abstract"].copy()
A["sim"] = [max(difflib.SequenceMatcher(None, " ".join(norm_tokens(a)), " ".join(norm_tokens(b))).ratio() for b in o.split(" || ")) for a, o in zip(A.title, A.oa_titles)]
A["shared_words"] = [max(len(set(norm_tokens(a)) & set(norm_tokens(b))) for b in o.split(" || ")) for a, o in zip(A.title, A.oa_titles)]
print("abstract matches:", len(A), "| title similarity quartiles:", A.sim.quantile([.1, .25, .5, .75]).round(2).to_dict(), "| share with similarity under 0.4:", round(100 * (A.sim < 0.4).mean(), 1), "% | with no title word in common:", round(100 * (A.shared_words == 0).mean(), 1), "% | works per paper:", A.n_works.value_counts().sort_index().to_dict())
low = A[A.sim < 0.4].sample(8, random_state=1)
for _, r in low.iterrows(): print(f"   low similarity {r.sim:.2f} | GS {r.gs} OA {r.cited_sum} | {r.title[:60]}  ->  {r.oa_titles[:75]}")
# agreement with Google Scholar (2021-2024), counting a paper not located as zero citations
O = R[(R.year <= 2024) & R.gs.notna() & (R.gs >= 0)].copy(); O["oa0"] = O.cited_sum.fillna(0)
for g, x in O.groupby("group"):
    f = x[x.found]; print(f"{g}: n {len(x)}; Spearman (not located = 0) {spearmanr(x.oa0, x.gs)[0]:.3f}; among located (n {len(f)}) {spearmanr(f.cited_sum, f.gs)[0]:.3f}; median GS {x.gs.median():.0f}, median OpenAlex {x.oa0.median():.0f}")
rj = O[O.group == "rejected"].assign(gsb=pd.cut(O[O.group == "rejected"].gs, [-1, 0, 4, 19, 99, 1e9], labels=["0", "1-4", "5-19", "20-99", "100+"]))
print("rejected 2021-2024, located (% by Google Scholar count):"); print((rj.groupby("gsb", observed=True)["found"].mean().mul(100).round(1)).to_dict(), "| n", rj.groupby("gsb", observed=True).size().to_dict())
print("rejected, cited at least once in OpenAlex, % by year:", R[R.group == "rejected"].groupby("year").apply(lambda x: round(100 * (x.cited_sum.fillna(0) > 0).mean(), 1)).to_dict())
print("2025: median OpenAlex citations (not located = 0):", R[R.year == 2025].assign(oa0=lambda d: d.cited_sum.fillna(0)).groupby("group").oa0.median().to_dict(), "| located:", R[R.year == 2025].groupby("group").found.mean().mul(100).round(1).to_dict())
open(os.path.join(C, "openalex_README.txt"), "a").write("\nStatus after day 2 (2026-12-19): all title batches done; pass 2 (abstract) done for the priority papers and part of the rest; 163 abstract batches still queued (name pass2_rest). Rows in openalex_rows_pass2.pkl. 2021 anomaly explained: no-DOI records of OpenReview pages, mostly uncited.\n")
