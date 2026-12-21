# Record of the analysis, cell 43 of the notebook (2026-12-18 19:41 UTC+1).
# OpenAlex download plan: ICLR 2021-2025 papers, queries grouped by title phrase.
# Reads: public sources.  Writes: openalex_plan.json, openalex_pilot.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, unicodedata, collections, random, urllib.parse
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache"); os.makedirs(C, exist_ok=True)
base = "/home/claude/data/paperlists"
src = {2021: base + "/repo/iclr/iclr2021.json", 2022: base + "/repo/iclr/iclr2022.json", 2023: base + "/repo/iclr/iclr2023.json", 2024: base + "/repo/iclr/iclr2024.json", 2025: base + "/iclr2025_lfs.json"}
ACC = {"Poster", "Spotlight", "Oral", "Top-5%", "Top-25%"}
def norm_tokens(s):
    s = unicodedata.normalize("NFKD", s or ""); s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.findall(r"[a-z0-9]+", s)
EDGE = " \t\"'“”‘’`.,;:!?()[]{}<>*"
SAFE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\Z")
def safe_runs(title):
    """runs of consecutive words that a search engine splits exactly as we do (plain letters and digits, inner hyphens)"""
    runs, cur = [], []
    for chunk in (title or "").split():
        if not any(ch.isalnum() for ch in chunk): continue            # a lone dash, ampersand, bar: no word, no break
        core = chunk.strip(EDGE)
        if core and SAFE.match(core): cur.extend(core.lower().split("-"))
        else:
            if cur: runs.append(cur)
            cur = []
    if cur: runs.append(cur)
    return runs
NTOK = 9
def phrase_of(title):
    runs = safe_runs(title)
    if not runs: return ""
    best = max(runs, key=len)                                           # first of the longest runs
    return " ".join(best[:NTOK])
def gs_int(v):
    try: return int(v)
    except Exception: return None
papers = []
for y, p in src.items():
    for q in json.load(open(p)):
        st = q.get("status") or ""
        grp = "accepted" if st in ACC else "rejected" if st == "Reject" else "withdrawn" if st == "Withdraw" else "other"
        fam = sorted({norm_tokens(a)[-1] for a in (q.get("author") or "").split(";") if norm_tokens(a)})
        papers.append({"year": y, "id": q["id"], "title": q.get("title") or "", "group": grp, "tokens": norm_tokens(q.get("title")), "families": fam,
                       "phrase": phrase_of(q.get("title")), "gs": gs_int(q.get("gs_citation"))})
n = len(papers); L = [len(p["phrase"].split()) for p in papers]
print("submissions:", n, "| phrase length in words:", dict(sorted(collections.Counter(min(l, 9) for l in L).items())))
print("papers whose phrase is the title's first words:", sum(" ".join(p["tokens"]).startswith(p["phrase"]) for p in papers), "| no usable phrase:", sum(l == 0 for l in L), "| phrase under 4 words:", sum(0 < l < 4 for l in L))
print("archived Google Scholar count present (>=0):", sum(p["gs"] is not None and p["gs"] >= 0 for p in papers), "| value counts of odd values:", collections.Counter(p["gs"] for p in papers if p["gs"] is None or p["gs"] < 0).most_common(3))

def pack(keys, max_chars, cap, extra=""):
    out, cur, nch = [], [], len("title.search:") + len(extra)
    for k in keys:
        add = len(k) + 2 + (4 if cur else 0)
        if cur and (nch + add > max_chars or len(cur) >= cap):
            out.append({"phrases": cur, "extra": extra}); cur, nch = [], len("title.search:") + len(extra); add = len(k) + 2
        cur.append(k); nch += add
    if cur: out.append({"phrases": cur, "extra": extra})
    return out
def filt(b): return "title.search:" + " OR ".join('"%s"' % k for k in b["phrases"]) + b["extra"]
def plan_for(sel, cap, max_chars=1990):
    longk = sorted({p["phrase"] for p in sel if len(p["phrase"].split()) >= 4})
    batches = pack(longk, max_chars, cap)
    for y in sorted({p["year"] for p in sel}):                           # short titles: small batches inside a window of years
        shortk = sorted({p["phrase"] for p in sel if p["year"] == y and 0 < len(p["phrase"].split()) < 4})
        batches += pack(shortk, max_chars, 5, extra=f",from_publication_date:{y-2}-01-01,to_publication_date:{y+3}-12-31")
    assert all(len(filt(b)) <= 2000 for b in batches)
    return batches
parts = {"P1_decided_2021_2024": [p for p in papers if p["group"] in ("accepted", "rejected") and p["year"] <= 2024],
         "P2_decided_2025": [p for p in papers if p["group"] in ("accepted", "rejected") and p["year"] == 2025],
         "P3_withdrawn": [p for p in papers if p["group"] == "withdrawn"]}
for cap in (24, 28, 32):
    print(f"phrases per call up to {cap}:", {k: len(plan_for(v, cap)) for k, v in parts.items()}, "| total", sum(len(plan_for(v, cap)) for v in parts.values()))
CAP = 28
plan = {k: plan_for(v, CAP) for k, v in parts.items()}
for k, v in parts.items():
    b = plan[k]; print(f"{k}: papers {len(v)}, calls {len(b)}, mean phrases per call {sum(len(x['phrases']) for x in b)/len(b):.1f}, longest filter {max(len(filt(x)) for x in b)}")
json.dump({"ntok": NTOK, "cap": CAP, "papers": papers, "plan": plan}, open(os.path.join(C, "openalex_plan.json"), "w"))

# eight test papers, drawn with a fixed seed: two accepted and six rejected with many, few and no Google Scholar citations
rng = random.Random(20261218)
def urlfor(ph): return "https://api.openalex.org/works?select=doi,title,publication_year,cited_by_count&filter=title.search:%22" + urllib.parse.quote(ph) + "%22"
pool = [p for p in parts["P1_decided_2021_2024"] if len(p["phrase"].split()) >= 6 and len(urlfor(p["phrase"])) <= 190 and p["gs"] is not None]
strata = [("accepted", lambda p: p["group"] == "accepted", 2), ("rejected, GS>=20", lambda p: p["group"] == "rejected" and p["gs"] >= 20, 2),
          ("rejected, GS 1-10", lambda p: p["group"] == "rejected" and 1 <= p["gs"] <= 10, 2), ("rejected, GS 0 or none", lambda p: p["group"] == "rejected" and p["gs"] <= 0, 2)]
pilot = []
for name, f, k in strata:
    cand = [p for p in pool if f(p)]; pick = rng.sample(cand, k)
    for p in pick: pilot.append({"stratum": name, **{x: p[x] for x in ("year", "id", "title", "gs", "phrase", "families")}})
json.dump(pilot, open(os.path.join(C, "openalex_pilot.json"), "w"))
for i, p in enumerate(pilot, 1):
    print(f"\n[{i}] {p['stratum']} | ICLR {p['year']} | GS (June 2025) {p['gs']} | {p['title']}\n    authors: {', '.join(p['families'][:6])}\n    {urlfor(p['phrase'])}")
