# Record of the analysis, cell 56 of the notebook (2026-12-19 08:08 UTC+1).
# Match all title searches; check of the 2021 cohort; test of the abstract search.
# Reads: openalex_state.json.  Writes: openalex_rows_pass1.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import pandas as pd, numpy as np, pickle
st = load_state(); papers = P["papers"]
dec = [p for p in papers if p["group"] in ("accepted", "rejected")]
rows = match_all(dec, st); R = pd.DataFrame(rows); R["gs"] = [p["gs"] for p in dec]; R["found"] = R.n_works > 0
pickle.dump(R, open(os.path.join(C, "openalex_rows_pass1.pkl"), "wb"))
t = R.groupby(["group", "year"])["found"].agg(["mean", "size"]); print("located by title, all decided papers:"); print((t["mean"].mul(100).round(1).astype(str) + "% (" + t["size"].astype(str) + ")").unstack(0).to_string())
print("overall:", {g: f"{100 * x.mean():.1f}% of {len(x)}" for g, x in R.groupby("group")["found"]})
# why 2021 differs: where do the located records of rejected papers come from, and how many have no citation at all
by_title = collections.defaultdict(list)
for b in st["done"]:
    if b["kind"] == "title":
        for w in b["works"]: by_title[" ".join(norm_tokens(w.get("title")))].append(w)
def src(p):
    ws = by_title.get(" ".join(p["tokens"]), [])
    if not ws: return "none"
    v = {(w.get("venue") or "no venue") for w in ws}; d = any(w.get("doi") for w in ws)
    arx = any("arxiv" in (w.get("doi") or "").lower() or "arxiv" in (w.get("venue") or "").lower() for w in ws)
    iclr = any("learning representations" in (w.get("venue") or "").lower() for w in ws)
    return "arXiv record" if arx else "ICLR record" if iclr else "other venue" if d else "no DOI, other"
R["src"] = [src(p) for p in dec]
rj = R[(R.group == "rejected") & R.found]
print("\nrejected papers located by title: kind of OpenAlex record, % by ICLR year"); print(pd.crosstab(rj.year, rj.src, normalize="index").mul(100).round(1).to_string())
print("\nrejected located: share with zero OpenAlex citations by year:", rj.groupby("year").apply(lambda x: round(100 * (x.cited_sum == 0).mean(), 1)).to_dict())
print("rejected: share located AND cited at least once, of all rejected, by year:", R[R.group == "rejected"].groupby("year").apply(lambda x: round(100 * (x.cited_sum.fillna(0) > 0).mean(), 1)).to_dict())
print("rejected: share with at least one Google Scholar citation (June 2025), by year:", R[R.group == "rejected"].groupby("year").apply(lambda x: round(100 * (x.gs.fillna(-1) >= 1).mean(), 1)).to_dict())
# pass 2: priority first (2025 edition, or cited in Google Scholar), then the rest
miss = {(r["year"], r["id"]) for r in rows if r["n_works"] == 0}
prio = [p for p in dec if (p["year"], p["id"]) in miss and (p["year"] == 2025 or (p["gs"] is not None and p["gs"] >= 1))]
rest = [p for p in dec if (p["year"], p["id"]) in miss and not (p["year"] == 2025 or (p["gs"] is not None and p["gs"] >= 1))]
bp = pass2_batches(prio, rows, {"accepted", "rejected"}); br = pass2_batches(rest, rows, {"accepted", "rejected"})
print(f"\nnot located by title: {len(miss)} (accepted {sum(p['group']=='accepted' for p in dec if (p['year'], p['id']) in miss)}); priority {len(prio)} papers -> {len(bp)} calls; rest {len(rest)} papers -> {len(br)} calls")
print("queued:", enqueue(st, "pass2_priority", bp), enqueue(st, "pass2_rest", br), "| queue", len(st["queue"]))
n_before = len(st["done"]); today = max(st["calls_by_day"]); made = run_queue(st, search_openalex, max_calls_today=st["calls_by_day"][today] + 10, pause=0.6)
new = st["done"][n_before:]; print("test batches:", [(len(b["phrases"]), len(b["works"])) for b in new])
rows_t = match_all(prio, st); print("priority papers located so far by abstract:", sum(r["n_works"] > 0 for r in rows_t), "| papers covered by the test batches:", sum(any(ph in {x for b in new for x in b['phrases']} for ph in p["aphrases"]) for p in prio))
for r in [r for r in rows_t if r["n_works"] > 0][:8]:
    p = next(q for q in prio if q["id"] == r["id"] and q["year"] == r["year"]); print(f"   ICLR {r['year']} GS {p['gs']} | OA cites {r['cited_sum']} | {p['title'][:55]}  ->  {r['oa_titles'][:70]}")
