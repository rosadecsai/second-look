# Record of the analysis, cell 48 of the notebook (2026-12-18 19:53 UTC+1).
# A phrase from the opening of each abstract.
# Reads: openalex_plan.json.  Writes: openalex_plan.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

def sentence_runs_pos(text, limit=220):
    """as sentence_runs, with the position (in words of the abstract) where each run starts"""
    runs, cur, start = [], [], 0
    def close():
        nonlocal cur
        if cur: runs.append((start, cur))
        cur = []
    for j, chunk in enumerate((text or "").split()[:limit]):
        if not any(ch.isalnum() for ch in chunk): close(); continue
        bracketed = any(ch in chunk for ch in "()[]{}$\\")
        core = chunk.strip(EDGE)
        if bracketed or not (core and ALPHA.match(core)): close(); continue
        if not cur: start = j
        cur.extend(core.lower().split("-"))
        if chunk[-1] in ".?!;:": close()
    close(); return runs
def abstract_phrases(text, k=8, opening=40):
    """up to three windows of k consecutive plain words from different sentences: the best one that starts in the opening
    words of the abstract, then the two most distinctive ones elsewhere"""
    wins = []
    for ri, (s, r) in enumerate(sentence_runs_pos(text)):
        for i in range(len(r) - k + 1):
            w = r[i:i + k]
            if min(len(t) for t in w) < 2 or len(set(w)) < k - 1: continue
            wins.append((sum(min(idf.get(t, cap_idf), cap_idf) for t in w) / k, ri, s, " ".join(w)))
    if not wins: return []
    wins.sort(key=lambda t: (-t[0], t[1])); out, used = [], set()
    first = next((w for w in wins if w[2] < opening), None)
    if first: out.append(first[3]); used.add(first[1])
    for w in wins:
        if len(out) >= 3: break
        if w[1] not in used: out.append(w[3]); used.add(w[1])
    return out
for p in papers: p["aphrases"] = abstract_phrases(abs_by[(p["year"], p["id"])])
print("abstract phrases per paper:", dict(sorted(collections.Counter(len(p["aphrases"]) for p in papers).items())))
json.dump({"ntok": old["ntok"], "cap": old["cap"], "papers": papers, "plan": plan}, open(os.path.join(C, "openalex_plan.json"), "w"))
pp = [p for p in papers if (p["year"], p["id"]) in pid]
for start in ("Breaking the Expressive", "Pareto Rank-Preserving"):
    p = next(q for q in papers if q["title"].startswith(start)); print(p["title"][:70], "| ICLR", p["year"])
    for ph in p["aphrases"]:
        u = "https://api.openalex.org/works?select=doi,title,publication_year,cited_by_count&filter=abstract.search:%22" + urllib.parse.quote(ph) + "%22"
        print("   ", len(u), u)
dec = [p for p in papers if p["group"] in ("accepted", "rejected")]; wd = [p for p in papers if p["group"] == "withdrawn"]
def n_calls(sel, share, groups, only=None):
    rng = random.Random(7); fake = [{"year": p["year"], "id": p["id"], "n_works": 0 if (rng.random() < share(p) and (only is None or only(p))) else 1} for p in sel]
    return sum(r["n_works"] == 0 for r in fake), len(pass2_batches(sel, fake, groups))
cited = lambda p: p["year"] == 2025 or (p["gs"] is not None and p["gs"] >= 1)
for label, sh in (("half", 0.5), ("a third", 1/3)):
    f = lambda p, sh=sh: sh if p["group"] == "rejected" else 0.05
    a = n_calls(dec, f, {"accepted", "rejected"}); b = n_calls(dec, f, {"accepted", "rejected"}, only=cited)
    print(f"pass 2, decided papers, if {label} of rejected and 5% of accepted are missing: {a[0]} papers, {a[1]} calls | only those with a Google Scholar citation in 2025 or from the 2025 edition: {b[0]} papers, {b[1]} calls")
print("rejected 2021-2024 with at least one Google Scholar citation (June 2025):", sum(p["group"] == "rejected" and p["year"] <= 2024 and p["gs"] is not None and p["gs"] >= 1 for p in papers), "of", sum(p["group"] == "rejected" and p["year"] <= 2024 for p in papers))
print("withdrawn pass 2 if 70% are missing:", n_calls(wd, lambda p: 0.7, {"withdrawn"}))
