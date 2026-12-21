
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
