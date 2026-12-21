# Record of the analysis, cell 42 of the notebook (2026-12-18 19:35 UTC+1).
# Which identifiers the public ICLR lists carry, for the match with OpenAlex.
# Reads: public sources.  Writes: openalex_plan.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, unicodedata, collections, textwrap
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache"); os.makedirs(C, exist_ok=True)
base = "/home/claude/data/paperlists"
src = {2021: base + "/repo/iclr/iclr2021.json", 2022: base + "/repo/iclr/iclr2022.json", 2023: base + "/repo/iclr/iclr2023.json", 2024: base + "/repo/iclr/iclr2024.json", 2025: base + "/iclr2025_lfs.json"}
ACC = {"Poster", "Spotlight", "Oral", "Top-5%", "Top-25%"}
def norm_tokens(s):
    s = unicodedata.normalize("NFKD", s or ""); s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.findall(r"[a-z0-9]+", s)
papers = []
for y, p in src.items():
    for q in json.load(open(p)):
        st = q.get("status") or ""
        grp = "accepted" if st in ACC else "rejected" if st == "Reject" else "withdrawn" if st == "Withdraw" else "other"
        toks = norm_tokens(q.get("title"))
        fam = sorted({norm_tokens(a)[-1] for a in (q.get("author") or "").split(";") if norm_tokens(a)})
        papers.append({"year": y, "id": q["id"], "title": q.get("title") or "", "group": grp, "tokens": toks, "families": fam})
print("ICLR 2021-2025 submissions in the public list:", len(papers))
print("by group:", dict(collections.Counter(p["group"] for p in papers)), "| by year:", dict(collections.Counter(p["year"] for p in papers)))
print("title length in words: median", sorted(len(p["tokens"]) for p in papers)[len(papers) // 2], "| titles with fewer than 4 words:", sum(len(p["tokens"]) < 4 for p in papers), "| empty titles:", sum(len(p["tokens"]) == 0 for p in papers))

NTOK = 9                                             # words of the title used as the exact phrase
def phrase(toks): return " ".join(toks[:NTOK])
def build(groups, max_chars=1900, max_phr=24, max_phr_short=6):
    """group papers by phrase; pack phrases into filter strings of at most max_chars characters"""
    byphr = collections.defaultdict(list)
    for p in papers:
        if p["group"] in groups and p["tokens"]: byphr[phrase(p["tokens"])].append((p["year"], p["id"]))
    longp = sorted(k for k in byphr if len(k.split()) >= 5); shortp = sorted(k for k in byphr if len(k.split()) < 5)
    batches = []
    for plist, cap in ((longp, max_phr), (shortp, max_phr_short)):
        cur, n = [], len("title.search:")
        for k in plist:
            add = len(k) + 2 + (4 if cur else 0)
            if cur and (n + add > max_chars or len(cur) >= cap): batches.append(cur); cur, n = [], len("title.search:"); add = len(k) + 2
            cur.append(k); n += add
        if cur: batches.append(cur)
    return byphr, batches
plan = {}
for name, groups in (("decided", {"accepted", "rejected"}), ("withdrawn", {"withdrawn"})):
    byphr, batches = build(groups)
    fl = ['title.search:' + " OR ".join(f'"{k}"' for k in b) for b in batches]
    assert max(map(len, fl)) <= 2000
    plan[name] = {"phrases": {k: v for k, v in byphr.items()}, "batches": batches}
    print(f"{name}: papers {sum(len(v) for v in byphr.values())}, distinct phrases {len(byphr)}, calls {len(batches)}, longest filter {max(map(len, fl))} chars, cost at $0.001 per search call: ${len(batches) * 0.001:.2f}")
print("example filter:", ('title.search:' + " OR ".join(f'"{k}"' for k in plan["decided"]["batches"][0]))[:300], "...")
json.dump({"ntok": NTOK, "papers": papers, "plan": plan}, open(os.path.join(C, "openalex_plan.json"), "w"))

runner = r'''
# Downloader for OpenAlex citation counts (run in a Claude Science cell once the user's OpenAlex key is saved in claude.ai Settings).
# It calls the plugin's own helper search_openalex, one request at a time, saves after every call and stops at the first error.
import os, json, time
def run_openalex(part="decided", max_calls=None, pause=0.7):
    C = os.path.join(os.environ["CS_WORKDIR"], ".cache")
    plan = json.load(open(os.path.join(C, "openalex_plan.json")))["plan"][part]
    out_path = os.path.join(C, f"openalex_raw_{part}.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}
    todo = [i for i in range(len(plan["batches"])) if str(i) not in done]
    print(f"{part}: {len(done)} calls already saved, {len(todo)} to go")
    made = 0
    for i in todo:
        if max_calls is not None and made >= max_calls: break
        flt = "title.search:" + " OR ".join('"%s"' % k for k in plan["batches"][i])
        try:
            works = search_openalex("", n=100, filters=flt)
        except Exception as e:                       # daily allowance used up, rate limit, refusal: stop and keep what is saved
            print("stopped at call", i, "|", type(e).__name__, "|", str(e)[:400]); break
        done[str(i)] = {"phrases": plan["batches"][i], "works": works, "full": len(works) >= 100}
        made += 1
        if made % 20 == 0 or made == 1:
            json.dump(done, open(out_path, "w")); print(f"  {made} calls made; last returned {len(works)} works")
        time.sleep(pause)
    json.dump(done, open(out_path, "w"))
    print(f"{part}: made {made} calls now; {len(done)} of {len(plan['batches'])} saved; batches that hit the 100-work cap: {sum(v['full'] for v in done.values())}")
    return done
'''
open(os.path.join(C, "openalex_runner.py"), "w").write(runner)

matcher = r'''
# Matching of OpenAlex works to ICLR submissions: same normalised title, citations summed over the versions that OpenAlex keeps apart.
import re, unicodedata, collections
def norm_tokens(s):
    s = unicodedata.normalize("NFKD", s or ""); s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.findall(r"[a-z0-9]+", s)
def match_works(papers, raw, year_window=(-1, 3)):
    bytitle = collections.defaultdict(list)
    for v in raw.values():
        for w in v["works"]:
            bytitle[" ".join(norm_tokens(w.get("title")))].append(w)
    rows = []
    for p in papers:
        key = " ".join(p["tokens"]); cands = bytitle.get(key, [])
        seen, keep = set(), []
        for w in cands:                              # drop exact repeats of one record
            sig = (w.get("doi"), w.get("year"), w.get("cited_by"), w.get("venue"))
            if sig in seen: continue
            seen.add(sig)
            yr = w.get("year")
            if yr is not None and not (p["year"] + year_window[0] <= int(yr) <= p["year"] + year_window[1]): continue
            keep.append(w)
        fam = set(p["families"])
        shared = [bool(fam & set(norm_tokens(str(w.get("authors"))))) for w in keep]
        rows.append({"year": p["year"], "id": p["id"], "n_versions": len(keep), "cited_sum": sum(int(w.get("cited_by") or 0) for w in keep) if keep else None,
                     "cited_max": max((int(w.get("cited_by") or 0) for w in keep), default=None), "any_shared_author": any(shared) if keep else None})
    return rows
'''
open(os.path.join(C, "openalex_match.py"), "w").write(matcher)
# test the matcher on the two papers seen in the syntax test (numbers as OpenAlex returned them today, anonymous test call)
exec(matcher)
test_raw = {"0": {"works": [{"title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "year": 2020, "cited_by": 73745, "doi": None, "authors": "Dosovitskiy; Beyer; Kolesnikov et al.", "venue": "arXiv"},
                            {"title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "year": 2021, "cited_by": 25144, "doi": None, "authors": "Dosovitskiy; Beyer; Kolesnikov et al.", "venue": "ICLR"},
                            {"title": "An Image is Worth 16x16 Words, What is a Video Worth?", "year": 2021, "cited_by": 165, "doi": None, "authors": "Sharir; Noy; Zelnik-Manor", "venue": "arXiv"},
                            {"title": "Score-Based Generative Modeling through Stochastic Differential Equations", "year": 2021, "cited_by": 7148, "doi": None, "authors": "Song; Sohl-Dickstein; Kingma et al.", "venue": "ICLR"},
                            {"title": "Score-Based Generative Modeling through Stochastic Differential Equations", "year": 2020, "cited_by": 8617, "doi": None, "authors": "Song; Sohl-Dickstein; Kingma et al.", "venue": "arXiv"}]}}
tp = [p for p in papers if p["year"] == 2021 and (" ".join(p["tokens"]).startswith("an image is worth 16x16 words transformers") or " ".join(p["tokens"]).startswith("score based generative modeling through stochastic differential"))]
for r, p in zip(match_works(tp, test_raw), tp): print("matcher test:", p["title"][:60], "->", r)
print("saved:", sorted(f for f in os.listdir(C) if f.startswith("openalex_")))
