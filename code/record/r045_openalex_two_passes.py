# Record of the analysis, cell 45 of the notebook (2026-12-18 19:51 UTC+1).
# Two passes (title, then abstract phrases) and a test of the match.
# Reads: openalex_plan.json.  Writes: openalex_plan.json, openalex_pilot.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, math, unicodedata, collections
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache")
JOB = r'''
# OpenAlex download for the ICLR cohorts, in two passes. Pass 1 looks each paper up by a phrase of its title; pass 2 looks
# the papers still missing up by two phrases of their abstract (a paper published later under a new title keeps its abstract).
# Every request goes through the literature skill's own helper, search_openalex, one at a time; progress is saved as it goes.
import os, json, re, time, math, unicodedata, collections, difflib, datetime
C = os.path.join(os.environ["CS_WORKDIR"], ".cache")
PLAN = os.path.join(C, "openalex_plan.json"); STATE = os.path.join(C, "openalex_state.json")
EDGE = " \t\"'“”‘’`.,;:!?()[]{}<>*"
def norm_tokens(s):
    s = unicodedata.normalize("NFKD", s or ""); s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.findall(r"[a-z0-9]+", s)
def oa_filter(b):
    field = "title.search:" if b["kind"] == "title" else "abstract.search:"
    return field + " OR ".join('"%s"' % k for k in b["phrases"]) + b.get("extra", "")
def load_state():
    if os.path.exists(STATE): return json.load(open(STATE))
    return {"queue": [], "done": [], "unresolved": [], "bad": [], "enqueued": [], "calls_by_day": {}}
def save_state(st):
    json.dump(st, open(STATE + ".tmp", "w")); os.replace(STATE + ".tmp", STATE)
def enqueue(st, name, batches):
    if name in st["enqueued"]: return 0
    st["queue"].extend(batches); st["enqueued"].append(name); save_state(st); return len(batches)
def run_queue(st, search, max_calls_today=950, pause=0.6, say_every=100):
    """send the queued batches one at a time; stop at the day's cap or at the first error that is not about one batch"""
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"); made = 0
    while st["queue"] and st["calls_by_day"].get(today, 0) < max_calls_today:
        b = st["queue"][0]
        try:
            works = search("", n=100, filters=oa_filter(b)); err = None
        except Exception as e:
            err = str(e)
            if not ("HTTP 400" in err or "HTTP 403" in err): print("stopped:", type(e).__name__, "|", err[:500]); break
            works = None
        st["queue"].pop(0); st["calls_by_day"][today] = st["calls_by_day"].get(today, 0) + 1; made += 1
        split = works is None or len(works) >= 100          # refused, or cut at 100 works (most cited first): ask again in halves
        if split and len(b["phrases"]) > 1:
            h = len(b["phrases"]) // 2; st["queue"][:0] = [dict(b, phrases=b["phrases"][:h]), dict(b, phrases=b["phrases"][h:])]
        elif works is None: st["bad"].append(b)
        else:
            if split: st["unresolved"].extend(b["phrases"])
            st["done"].append(dict(b, works=works))
        if made % say_every == 0: save_state(st); print(f"  {made} calls made now, {len(st['queue'])} batches left")
        time.sleep(pause)
    save_state(st)
    print(f"calls made now {made}; today {st['calls_by_day'].get(today, 0)}; batches done {len(st['done'])}, left {len(st['queue'])}, cut at 100 works {len(st['unresolved'])}, refused {len(st['bad'])}")
    return made
def name_sets(author_string):
    out = []
    for name in (author_string or "").replace(" et al.", "").split(";"):
        t = set(x for x in norm_tokens(name) if len(x) >= 2)
        if len(t) >= 2: out.append(t)
    return out
def same_person(a, b): return a == b or ((a < b or b < a) and len(a & b) >= 2)
def work_id(w): return (w.get("doi") or "", " ".join(norm_tokens(w.get("title"))), w.get("year"), w.get("venue") or "")
def match_all(papers, st):
    """per paper: the OpenAlex works taken as the same paper, and how they were found"""
    by_title = collections.defaultdict(list); near = collections.defaultdict(list); by_abs = collections.defaultdict(list)
    for b in st["done"]:
        for w in b["works"]:
            w["_nt"] = " ".join(norm_tokens(w.get("title")))
            if b["kind"] == "title": by_title[w["_nt"]].append(w)
        for ph in b["phrases"]:
            (near if b["kind"] == "title" else by_abs)[ph].extend(b["works"])
    rows = []
    for p in papers:
        nt = " ".join(p["tokens"]); y = p["year"]; names = [set(n) for n in p["names"]]; fam = set(p["families"]); found = {}
        for w in by_title.get(nt, []):
            wy = w.get("year"); ok_year = wy is None or y - 2 <= int(wy) <= y + 5
            wn = name_sets(w.get("authors")); shares = any(same_person(a, n) for a in wn for n in names)
            if (len(p["tokens"]) >= 5 and ok_year) or shares: found[work_id(w)] = (w, "title")
        for w in near.get(p["phrase"], []):
            if work_id(w) in found or not w["_nt"]: continue
            wn = name_sets(w.get("authors")); fams = set().union(*wn) if wn else set()
            if difflib.SequenceMatcher(None, nt, w["_nt"]).ratio() >= 0.90 and (fam & fams): found[work_id(w)] = (w, "title, small change")
        if not found:
            for ph in p.get("aphrases", []):
                for w in by_abs.get(ph, []):
                    wy = w.get("year"); wn = name_sets(w.get("authors"))
                    if wy is not None and y - 2 <= int(wy) <= y + 5 and any(same_person(a, n) for a in wn for n in names): found[work_id(w)] = (w, "abstract")
        cites = [int(w.get("cited_by") or 0) for w, _ in found.values()]
        rows.append({"year": y, "id": p["id"], "group": p["group"], "n_works": len(found), "cited_sum": sum(cites) if cites else None, "cited_max": max(cites) if cites else None,
                     "how": "; ".join(sorted({h for _, h in found.values()})) if found else "", "oa_titles": " || ".join(sorted({w.get("title") or "" for w, _ in found.values()}))})
    return rows
def pass2_batches(papers, rows, groups, max_chars=1990, cap=26):
    """batches of abstract phrases for the papers still missing; no two papers that share an author's name go in one batch,
    so that a work found by a batch can be told apart by its authors"""
    missing = {(r["year"], r["id"]) for r in rows if r["n_works"] == 0}
    out = []
    for y in sorted({p["year"] for p in papers}):
        extra = f",from_publication_date:{y-2}-01-01,to_publication_date:{y+5}-12-31"; open_b = []
        for p in papers:
            if p["year"] != y or p["group"] not in groups or (p["year"], p["id"]) not in missing or not p.get("aphrases"): continue
            keys = {" ".join(sorted(n)) for n in p["names"]}; need = sum(len(k) + 6 for k in p["aphrases"])
            for b in open_b:
                if len(b["phrases"]) + len(p["aphrases"]) <= cap and b["_chars"] + need <= max_chars and not (b["_names"] & keys):
                    b["phrases"].extend(p["aphrases"]); b["_chars"] += need; b["_names"] |= keys; break
            else:
                open_b.append({"kind": "abstract", "phrases": list(p["aphrases"]), "extra": extra, "_chars": len("abstract.search:") + len(extra) + need, "_names": set(keys)})
            open_b = [b for b in open_b if len(b["phrases"]) < cap - 1 and b["_chars"] < max_chars - 150] + [b for b in open_b if not (len(b["phrases"]) < cap - 1 and b["_chars"] < max_chars - 150)]
        out += [{"kind": "abstract", "phrases": b["phrases"], "extra": b["extra"]} for b in open_b]
    assert all(len(oa_filter(b)) <= 2000 for b in out)
    return out
'''
open(os.path.join(C, "openalex_job.py"), "w").write(JOB)
exec(JOB)

# ---- the list of papers again, now with author names and two phrases of the abstract
base = "/home/claude/data/paperlists"
src = {2021: base + "/repo/iclr/iclr2021.json", 2022: base + "/repo/iclr/iclr2022.json", 2023: base + "/repo/iclr/iclr2023.json", 2024: base + "/repo/iclr/iclr2024.json", 2025: base + "/iclr2025_lfs.json"}
ACC = {"Poster", "Spotlight", "Oral", "Top-5%", "Top-25%"}
old = json.load(open(os.path.join(C, "openalex_plan.json"))); phrase_by = {(p["year"], p["id"]): p["phrase"] for p in old["papers"]}
ALPHA = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*\Z")
def alpha_runs(text, limit=160):
    runs, cur = [], []
    for chunk in (text or "").split()[:limit]:
        if not any(ch.isalnum() for ch in chunk): continue
        core = chunk.strip(EDGE)
        if core and ALPHA.match(core): cur.extend(core.lower().split("-"))
        else:
            if cur: runs.append(cur)
            cur = []
    if cur: runs.append(cur)
    return runs
raw = []
for y, pth in src.items():
    for q in json.load(open(pth)): raw.append((y, q))
df = collections.Counter()
for y, q in raw: df.update({t for r in alpha_runs(q.get("abstract")) for t in r})
N = len(raw)
def abstract_phrases(text, k=8):
    """two windows of k consecutive plain words, far apart, each the most distinctive of its kind (rare words score higher)"""
    wins = []
    for ri, r in enumerate(alpha_runs(text)):
        for i in range(len(r) - k + 1):
            w = r[i:i + k]; wins.append((sum(math.log(N / df[t]) for t in w) / k, ri, i, " ".join(w)))
    if not wins: return []
    wins.sort(key=lambda t: (-t[0], t[1], t[2])); first = wins[0]
    second = next((w for w in wins[1:] if w[1] != first[1] or abs(w[2] - first[2]) >= 2 * k), None)
    return [first[3]] + ([second[3]] if second else [])
papers = []
for y, q in raw:
    st = q.get("status") or ""
    grp = "accepted" if st in ACC else "rejected" if st == "Reject" else "withdrawn" if st == "Withdraw" else "other"
    names = [sorted(set(x for x in norm_tokens(a) if len(x) >= 2)) for a in (q.get("author") or "").split(";")]
    names = [n for n in names if len(n) >= 2]
    try: gs = int(q.get("gs_citation"))
    except Exception: gs = None
    papers.append({"year": y, "id": q["id"], "title": q.get("title") or "", "group": grp, "tokens": norm_tokens(q.get("title")),
                   "families": sorted({norm_tokens(a)[-1] for a in (q.get("author") or "").split(";") if norm_tokens(a)}), "names": names,
                   "phrase": phrase_by[(y, q["id"])], "aphrases": abstract_phrases(q.get("abstract")), "gs": gs})
print("papers:", len(papers), "| with two abstract phrases:", sum(len(p["aphrases"]) == 2 for p in papers), "| with one:", sum(len(p["aphrases"]) == 1 for p in papers), "| with none:", sum(not p["aphrases"] for p in papers), "| without author names:", sum(not p["names"] for p in papers))
plan = {k: [dict(b, kind="title") for b in v] for k, v in old["plan"].items()}
json.dump({"ntok": old["ntok"], "cap": old["cap"], "papers": papers, "plan": plan}, open(os.path.join(C, "openalex_plan.json"), "w"))
print("pass 1 (title) calls:", {k: len(v) for k, v in plan.items()}, "| total", sum(len(v) for v in plan.values()))

# ---- how large pass 2 can get: if every rejected paper, or half of them, had to be looked up by its abstract
import random
dec = [p for p in papers if p["group"] in ("accepted", "rejected")]
for label, share_rej, share_acc in (("all rejected and 5% of accepted", 1.0, 0.05), ("half of rejected and 5% of accepted", 0.5, 0.05), ("a third of rejected and 5% of accepted", 1/3, 0.05)):
    rng = random.Random(7); fake = [{"year": p["year"], "id": p["id"], "n_works": 0 if rng.random() < (share_rej if p["group"] == "rejected" else share_acc) else 1} for p in dec]
    b2 = pass2_batches(dec, fake, {"accepted", "rejected"}); print(f"pass 2 if {label} are missing: {sum(r['n_works'] == 0 for r in fake)} papers, {len(b2)} calls")
ex = next(p for p in papers if p["id"] == "PxTIG12RRHS"); print("example abstract phrases:", ex["title"][:50], "->", ex["aphrases"])

# ---- test of the matching on the eight test papers, with what OpenAlex answered today (read through the web fetch tool)
pilot = json.load(open(os.path.join(C, "openalex_pilot.json"))); pid = {(p["year"], p["id"]) for p in pilot}
pp = [p for p in papers if (p["year"], p["id"]) in pid]
T = lambda title, year, cites, doi=None, authors=None: {"title": title, "year": year, "cited_by": cites, "doi": doi, "authors": authors, "venue": None}
st = {"done": [
  {"kind": "title", "phrases": [p["phrase"] for p in pp], "works": [
     T("Evaluating Representations with Readout Model Switching", 2023, 2, "10.48550/arxiv.2302.09579"),
     T("On the Universality of Rotation Equivariant Point Cloud Networks", 2021, 118, "10.48550/arxiv.2010.02449"),
     T("On The Impact of Machine Learning Randomness on Group Fairness", 2023, 72, "10.1145/3593013.3594116"),
     T("Memory Augmented Design of Graph Neural Networks", 2021, 2),
     T("MiniFold: Simple, Fast, and Accurate Protein Structure Prediction", 2025, 5)]},
  {"kind": "abstract", "phrases": next(p for p in pp if p["title"].startswith("Breaking"))["aphrases"], "works": [
     T("Provably Powerful Graph Networks", 2019, 659, "10.48550/arxiv.1905.11136"),
     T("Breaking the Expression Bottleneck of Graph Neural Networks", 2022, 25, "10.1109/tkde.2022.3168070", "Mingqi Yang; Yanming Shen; Heng Qi et al.")]},
  {"kind": "abstract", "phrases": next(p for p in pp if p["title"].startswith("Pareto"))["aphrases"], "works": [
     T("Pareto Rank-Preserving Supernetwork for Hardware-Aware Neural Architecture Search", 2023, 3, "10.3233/faia230276", "Hadjer Benmeziane; Kaoutar El Maghraoui; Hamza Ouarnoughi et al.")]}]}
rows = match_all(pp, st); g = {(p["year"], p["id"]): p for p in pp}
print("\nmatching test (GS = Google Scholar count archived in June 2025):")
for r in rows:
    p = g[(r["year"], r["id"])]; print(f"  ICLR {r['year']} {r['group']:8s} GS {p['gs']:>4} | OpenAlex works {r['n_works']}, citations {r['cited_sum']} | found by: {r['how'] or '-'} | {p['title'][:58]}")
print("located:", sum(r["n_works"] > 0 for r in rows), "of", len(rows), "| by group:", dict(collections.Counter((r["group"], r["n_works"] > 0) for r in rows)))
