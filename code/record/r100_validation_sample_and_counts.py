# Record of the analysis, cell 100 of the notebook (2026-12-20 09:06 UTC+1).
# Validation sample of the matching with the candidate actually matched; counts of near misses.
# Reads: public sources, audit_res4.pkl, accepted_pool.pkl.  Writes: match_counts_v14.json, match_sample_v14b.txt (data/match_validation_sample.txt).
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, pickle, math, collections, time
import numpy as np, pandas as pd
import scipy.sparse as sp
D = "/home/claude/data"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); t0 = time.time()
R4 = pickle.load(open(os.path.join(CACHE, "audit_res4.pkl"), "rb")); M = R4["M"].copy()
M = M[M.year <= 2025].reset_index(drop=True)
print("sample:", len(M), "| later accepted:", int(M["pub"].sum()), "| share %.4f" % M["pub"].mean())
POOL = pickle.load(open(os.path.join(CACHE, "accepted_pool.pkl"), "rb"))
MAIN = {"poster", "oral", "spotlight", "top-5%", "top-25%", "notable-top-5%", "notable-top-25%"}
POOL = [p for p in POOL if not (p["venue"] == "iclr" and p["status"].lower() not in MAIN)]
def norm(t): return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
FILES = {2021: "paperlists/repo/iclr/iclr2021.json", 2022: "paperlists/repo/iclr/iclr2022.json", 2023: "paperlists/repo/iclr/iclr2023.json", 2024: "paperlists/repo/iclr/iclr2024.json", 2025: "paperlists/iclr2025_lfs.json"}
DOC = {}
for y, f in FILES.items():
    DOC[y] = {p.get("id"): dict(title=p.get("title") or "", abstract=p.get("abstract") or "",
                                authors={a.strip().lower() for a in (p.get("author") or "").replace(",", ";").split(";") if a.strip()})
              for p in json.load(open(f"{D}/{f}", encoding="utf-8"))}
tok = re.compile(r"[a-z]{3,}")
def tfidf(texts_a, texts_b):
    docs = [collections.Counter(tok.findall(t.lower())) for t in texts_a + texts_b]
    df = collections.Counter(w for d in docs for w in d); N = len(docs)
    vocab = {w: j for j, w in enumerate(w for w, c_ in df.items() if 2 <= c_ <= 0.10 * N)}
    r, ci, v = [], [], []
    for i, d in enumerate(docs):
        for w, f in d.items():
            j = vocab.get(w)
            if j is not None: r.append(i); ci.append(j); v.append((1 + math.log(f)) * math.log(N / df[w]))
    Mx = sp.csr_matrix((v, (r, ci)), shape=(N, len(vocab)), dtype=np.float32)
    nrm = np.sqrt(Mx.multiply(Mx).sum(axis=1)).A1; nrm[nrm == 0] = 1; Mx = sp.diags((1 / nrm).astype(np.float32)) @ Mx
    return Mx[:len(texts_a)].tocsr(), Mx[len(texts_a):].tocsr()

rng = np.random.default_rng(20261220)
M["rule"] = np.where((M.cos >= 0.55) & (M.shared > 0), "text", np.where(M.exact & (M.exact_shared > 0), "title", ""))
grp = {
  "MATCHED": M.index[M["pub"] == 1],
  "NEAR 0.45-0.55, shared author, not matched": M.index[(M["pub"] == 0) & (M.cos >= 0.45) & (M.cos < 0.55) & (M.shared > 0)],
  "NEAR 0.35-0.45, shared author, not matched": M.index[(M["pub"] == 0) & (M.cos >= 0.35) & (M.cos < 0.45) & (M.shared > 0)],
  "SIMILAR >=0.55, no shared author, authors known both sides": M.index[(M["pub"] == 0) & (M.cos >= 0.55) & (M.shared == 0) & M.have_auth],
}
counts = {k: int(len(v)) for k, v in grp.items()}
print("counts:", counts, "| matched by rule:", M[M["pub"] == 1].rule.value_counts().to_dict())
want = {"MATCHED": 100, "NEAR 0.45-0.55, shared author, not matched": 60, "NEAR 0.35-0.45, shared author, not matched": 40, "SIMILAR >=0.55, no shared author, authors known both sides": 40}
pick = {k: set(rng.choice(np.array(v), size=min(want[k], len(v)), replace=False).tolist()) for k, v in grp.items()}
allpick = set().union(*pick.values())
rec = {}
for y in (2021, 2022, 2023, 2024, 2025):
    My = M[M.year == y]; src = list(My.id)
    tg = [p for p in POOL if (p["year"] in (y, y + 1, y + 2)) and not (p["venue"] in ("iclr", "aaai") and p["year"] == y)]
    tit = collections.defaultdict(list)
    for k, p in enumerate(tg):
        nt = norm(p["title"])
        if len(nt) >= 20: tit[nt].append(k)
    A, Bm = tfidf([DOC[y][i]["title"] + ". " + DOC[y][i]["abstract"] for i in src], [p["title"] + ". " + p["abstract"] for p in tg]); Bt = Bm.T.tocsr()
    pos = {i: k for k, i in enumerate(src)}
    for ix in My.index:
        if ix not in allpick: continue
        row = M.loc[ix]; i = row.id; k = pos[i]
        s = (A[k] @ Bt).toarray().ravel(); j = int(s.argmax()); cos = float(s[j]); au = DOC[y][i]["authors"]
        cand = j; how = "text"
        if not (cos >= 0.55 and len(au & tg[j]["authors"]) > 0) and row["pub"] == 1:
            ex = tit.get(norm(DOC[y][i]["title"]), [])
            if ex:
                cand = max(ex, key=lambda e: len(au & tg[e]["authors"])); how = "title"
        b = tg[cand]
        rec[ix] = dict(year=y, cos_now=cos, cos_rec=float(row.cos), how=how, venue=b["venue"], vyear=b["year"], sh=len(au & b["authors"]), na=len(au), nb=len(b["authors"]),
                       ta=DOC[y][i]["title"], tb=b["title"], aa=DOC[y][i]["abstract"][:260].replace("\n", " "), ab=(b["abstract"] or "")[:260].replace("\n", " "),
                       sim_cand=float(s[cand]))
    print(y, "done (%.0f s)" % (time.time() - t0))
dif = max(abs(r["cos_now"] - r["cos_rec"]) for r in rec.values())
print("largest difference between recomputed and recorded similarity: %.4f" % dif)
L = []
for name in grp:
    ids = sorted(pick[name]); L.append(f"===== {name}: sample {len(ids)} of {counts[name]}")
    for n, ix in enumerate(ids, 1):
        r = rec[ix]
        L.append(f"[{n}] ICLR {r['year']} -> {r['venue']} {r['vyear']} | sim {r['sim_cand']:.2f} | shared authors {r['sh']} (ICLR lists {r['na']}, other lists {r['nb']}) | rule {r['how']}")
        L.append("   A: " + r["ta"][:150]); L.append("   B: " + r["tb"][:150])
        L.append("   a: " + r["aa"]); L.append("   b: " + r["ab"])
open(os.path.join(CACHE, "match_sample_v14b.txt"), "w", encoding="utf-8").write("\n".join(L))
json.dump({"counts": counts, "by_rule": M[M["pub"] == 1].rule.value_counts().to_dict(), "n": int(len(M)), "pub": int(M["pub"].sum())}, open(os.path.join(CACHE, "match_counts_v14.json"), "w"))
print("written", len(L), "lines (%.0f s)" % (time.time() - t0))
