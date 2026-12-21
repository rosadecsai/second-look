# Record of the analysis, cell 53 of the notebook (2026-12-18 20:52 UTC+1).
# Match the downloaded works to the ICLR papers.
# Reads: openalex_state.json.  Writes: openalex_rows_pass1.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import pandas as pd, numpy as np, pickle
from scipy.stats import spearmanr
st = load_state(); papers = P["papers"]
done_ph = {ph for b in st["done"] if b["kind"] == "title" for ph in b["phrases"]}; cut = set(st["unresolved"])
cov = [p for p in papers if p["group"] in ("accepted", "rejected") and p["phrase"] in done_ph]
rows = match_all(cov, st); R = pd.DataFrame(rows); R["gs"] = [p["gs"] for p in cov]; R["cut"] = [p["phrase"] in cut for p in cov]
R["found"] = R["n_works"] > 0
pickle.dump(R, open(os.path.join(C, "openalex_rows_pass1.pkl"), "wb"))
dec_all = sum(p["group"] in ("accepted", "rejected") for p in papers)
print(f"decided papers searched today: {len(R)} of {dec_all}; still queued: {dec_all - len(R)}; papers whose phrase was cut at 100 works: {int(R['cut'].sum())}")
print("\nshare located by title, by group and ICLR year (n in brackets):")
t = R.groupby(["group", "year"])["found"].agg(["mean", "size"]); print((t["mean"].mul(100).round(1).astype(str) + "% (" + t["size"].astype(str) + ")").unstack(0).to_string())
print("overall:", {g: f"{100 * x.mean():.1f}% of {len(x)}" for g, x in R.groupby("group")["found"]})
print("how found:", R.loc[R.found, "how"].value_counts().to_dict(), "| works per located paper:", R.loc[R.found, "n_works"].value_counts().sort_index().to_dict())
old = R[(R.year <= 2024) & R.gs.notna() & (R.gs >= 0)]
print("\n2021-2024, by Google Scholar count of June 2025 -> share located in OpenAlex by title:")
old = old.assign(gsb=pd.cut(old.gs, [-1, 0, 4, 19, 99, 1e9], labels=["0", "1-4", "5-19", "20-99", "100+"]))
t2 = old.groupby(["group", "gsb"], observed=True)["found"].agg(["mean", "size"]); print((t2["mean"].mul(100).round(1).astype(str) + "% (" + t2["size"].astype(str) + ")").unstack(0).to_string())
f = old[old.found]
for g, x in f.groupby("group"):
    print(f"{g}: n {len(x)}; Spearman OpenAlex sum vs GS {spearmanr(x.cited_sum, x.gs)[0]:.3f}; max vs GS {spearmanr(x.cited_max, x.gs)[0]:.3f}; median GS {x.gs.median():.0f}, median OpenAlex sum {x.cited_sum.median():.0f}, max {x.cited_max.median():.0f}")
for y, x in f.groupby("year"): print(f"  ICLR {y}: n {len(x)}; Spearman sum vs GS {spearmanr(x.cited_sum, x.gs)[0]:.3f}; median GS {x.gs.median():.0f}; median OpenAlex sum {x.cited_sum.median():.0f}")
r25 = R[(R.year == 2025) & R.found]; print("2025 located:", len(r25), "| median OpenAlex citations by group:", r25.groupby("group").cited_sum.median().to_dict())
miss = R[~R.found]; print("\nnot located by title, to look up by abstract:", miss.groupby("group").size().to_dict(), "| of them 2021-2024 with a GS citation or from 2025:", int(((miss.year == 2025) | (miss.gs.fillna(-1) >= 1)).sum()))
b2 = pass2_batches(cov, rows, {"accepted", "rejected"}); print("pass-2 calls needed for all of them:", len(b2), "| title batches still queued:", len(st["queue"]))
