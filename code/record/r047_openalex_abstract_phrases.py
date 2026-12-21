# Record of the analysis, cell 47 of the notebook (2026-12-18 19:52 UTC+1).
# More robust abstract phrases.
# Reads: openalex_plan.json.  Writes: openalex_plan.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import statistics
def sentence_runs(text, limit=220):
    """runs of plain words that stay inside one sentence and contain no bracketed aside, formula or number"""
    runs, cur = [], []
    def close():
        nonlocal cur
        if cur: runs.append(cur)
        cur = []
    for chunk in (text or "").split()[:limit]:
        if not any(ch.isalnum() for ch in chunk): close(); continue
        bracketed = any(ch in chunk for ch in "()[]{}$\\")
        core = chunk.strip(EDGE)
        if bracketed or not (core and ALPHA.match(core)): close(); continue
        cur.extend(core.lower().split("-"))
        if chunk[-1] in ".?!;:": close()
    close(); return runs
df2 = collections.Counter()
for y, q in raw: df2.update({t for r in sentence_runs(q.get("abstract")) for t in r})
idf = {t: math.log(N / c) for t, c in df2.items()}; cap_idf = statistics.quantiles(idf.values(), n=10)[5]   # tokens rarer than the median token count the same
print("cap on a word's rarity score:", round(cap_idf, 2), "| distinct words:", len(idf))
def abstract_phrases(text, k=8):
    wins = []
    for ri, r in enumerate(sentence_runs(text)):
        for i in range(len(r) - k + 1):
            w = r[i:i + k]
            if min(len(t) for t in w) < 2 or len(set(w)) < k - 1: continue
            wins.append((sum(min(idf[t], cap_idf) for t in w) / k, ri, i, " ".join(w)))
    if not wins: return []
    wins.sort(key=lambda t: (-t[0], t[1], t[2])); first = wins[0]
    second = next((w for w in wins[1:] if w[1] != first[1]), None) or next((w for w in wins[1:] if abs(w[2] - first[2]) >= 2 * k), None)
    return [first[3]] + ([second[3]] if second else [])
abs_by = {(y, q["id"]): q.get("abstract") for y, q in raw}
for p in papers: p["aphrases"] = abstract_phrases(abs_by[(p["year"], p["id"])])
print("with two abstract phrases:", sum(len(p["aphrases"]) == 2 for p in papers), "| one:", sum(len(p["aphrases"]) == 1 for p in papers), "| none:", sum(not p["aphrases"] for p in papers), "| none among accepted or rejected:", sum(not p["aphrases"] and p["group"] in ("accepted", "rejected") for p in papers))
json.dump({"ntok": old["ntok"], "cap": old["cap"], "papers": papers, "plan": plan}, open(os.path.join(C, "openalex_plan.json"), "w"))
pp = [p for p in papers if (p["year"], p["id"]) in pid]
for start in ("Breaking the Expressive", "Pareto Rank-Preserving", "Score-Based Generative Modeling through"):
    p = next(q for q in papers if q["title"].startswith(start))
    print(p["title"][:70], "| ICLR", p["year"])
    for ph in p["aphrases"]:
        u = "https://api.openalex.org/works?select=doi,title,publication_year,cited_by_count&filter=abstract.search:%22" + urllib.parse.quote(ph) + "%22"
        print("   ", len(u), u)
dec = [p for p in papers if p["group"] in ("accepted", "rejected")]
for label, share_rej in (("half", 0.5), ("a third", 1/3)):
    rng = random.Random(7); fake = [{"year": p["year"], "id": p["id"], "n_works": 0 if rng.random() < (share_rej if p["group"] == "rejected" else 0.05) else 1} for p in dec]
    print(f"pass 2 if {label} of rejected and 5% of accepted are missing: {sum(r['n_works'] == 0 for r in fake)} papers, {len(pass2_batches(dec, fake, {'accepted', 'rejected'}))} calls")
