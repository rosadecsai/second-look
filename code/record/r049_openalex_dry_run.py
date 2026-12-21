# Record of the analysis, cell 49 of the notebook (2026-12-18 19:55 UTC+1).
# Dry run of the download without network.
# Reads: openalex_plan.json.  Writes: openalex_pilot.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import tempfile, copy
exec(open(os.path.join(C, "openalex_job.py")).read())
real_state = STATE; STATE = os.path.join(tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")), "state.json")
P = json.load(open(PLAN)); papers = P["papers"]; plan = P["plan"]
test_batches = [copy.deepcopy(b) for b in plan["P1_decided_2021_2024"][:6]]
flood = test_batches[1]["phrases"][3]; refuse = test_batches[2]["phrases"][0]; calls = {"n": 0, "limit_at": 9}
def fake_search(query, n=10, filters="", sort=""):
    calls["n"] += 1
    if calls["n"] == calls["limit_at"]: raise RuntimeError("The request to OpenAlex ended in HTTP 429. The daily allowance is used up")
    phrases = re.findall(r'"([^"]+)"', filters)
    if refuse in phrases: raise RuntimeError("The request to OpenAlex ended in HTTP 400. Call once more without the sort order")
    if flood in phrases: return [{"title": "x", "year": 2021, "cited_by": 1, "doi": None, "authors": None, "venue": None}] * 100
    return [{"title": ph, "year": 2021, "cited_by": 1, "doi": None, "authors": None, "venue": None} for ph in phrases]
st = load_state(); print("queued:", enqueue(st, "test", test_batches), "| queued again (should be 0):", enqueue(st, "test", test_batches))
run_queue(st, fake_search, max_calls_today=950, pause=0, say_every=1000)              # stops at the simulated 429
st = load_state(); calls["limit_at"] = -1; run_queue(st, fake_search, max_calls_today=950, pause=0, say_every=1000)   # resumes from the saved state
st = load_state(); want = sorted(ph for b in test_batches for ph in b["phrases"]); got = sorted([ph for b in st["done"] for ph in b["phrases"]] + [ph for b in st["bad"] for ph in b["phrases"]])
print("every phrase accounted for once:", want == got, "| phrase that floods kept apart:", st["unresolved"] == [flood], "| refused phrase kept apart:", [b["phrases"] for b in st["bad"]] == [[refuse]])
st2 = load_state(); st2["queue"] = [copy.deepcopy(b) for b in plan["P2_decided_2025"][:30]]; st2["calls_by_day"] = {}; calls["n"] = 0
made = run_queue(st2, fake_search, max_calls_today=10, pause=0, say_every=1000); print("daily cap respected:", made == 10 and len(st2["queue"]) == 20)
STATE = real_state; print("real state file untouched (exists: %s)" % os.path.exists(STATE))

# final matching test on the eight test papers, with the phrases the program itself builds
pilot = json.load(open(os.path.join(C, "openalex_pilot.json"))); pid = {(p["year"], p["id"]) for p in pilot}; pp = [p for p in papers if (p["year"], p["id"]) in pid]
T = lambda title, year, cites, doi=None, authors=None: {"title": title, "year": year, "cited_by": cites, "doi": doi, "authors": authors, "venue": None}
b4 = next(p for p in pp if p["title"].startswith("Breaking")); b5 = next(p for p in pp if p["title"].startswith("Pareto"))
assert b4["aphrases"][0] == "neighborhood aggregation gnns were at most as powerful" and b5["aphrases"][1] == "supernetwork training methodology that preserves the pareto ranking"
st = {"done": [
  {"kind": "title", "phrases": [p["phrase"] for p in pp], "works": [
     T("Evaluating Representations with Readout Model Switching", 2023, 2, "10.48550/arxiv.2302.09579"), T("On the Universality of Rotation Equivariant Point Cloud Networks", 2021, 118, "10.48550/arxiv.2010.02449"),
     T("On The Impact of Machine Learning Randomness on Group Fairness", 2023, 72, "10.1145/3593013.3594116"), T("Memory Augmented Design of Graph Neural Networks", 2021, 2),
     T("MiniFold: Simple, Fast, and Accurate Protein Structure Prediction", 2025, 5)]},
  {"kind": "abstract", "phrases": b4["aphrases"], "works": [T("Breaking the Expression Bottleneck of Graph Neural Networks", 2022, 25, "10.1109/tkde.2022.3168070", "Mingqi Yang; Yanming Shen; Heng Qi et al.")]},
  {"kind": "abstract", "phrases": b5["aphrases"], "works": [T("Pareto Rank-Preserving Supernetwork for Hardware-Aware Neural Architecture Search", 2023, 3, "10.3233/faia230276", "Hadjer Benmeziane; Kaoutar El Maghraoui; Hamza Ouarnoughi et al.")]}]}
rows1 = match_all(pp, {"done": st["done"][:1]}); rows2 = match_all(pp, st)
print("located by title alone:", sum(r["n_works"] > 0 for r in rows1), "of 8 | after the abstract pass:", sum(r["n_works"] > 0 for r in rows2), "of 8")
print("by group after both passes:", dict(collections.Counter((r["group"], "found" if r["n_works"] else "not found") for r in rows2)))
b2 = pass2_batches(pp, rows1, {"accepted", "rejected"}); print("pass-2 batches for the three test papers still missing after pass 1:", len(b2), "| phrases:", sum(len(b["phrases"]) for b in b2), "| longest filter:", max(len(oa_filter(b)) for b in b2))
print("plan saved:", {k: len(v) for k, v in plan.items()}, "| papers:", len(papers), "| decided:", sum(p["group"] in ("accepted", "rejected") for p in papers), "| withdrawn:", sum(p["group"] == "withdrawn" for p in papers))
