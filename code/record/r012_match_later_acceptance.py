# Record of the analysis, cell 12 of the notebook (2026-12-18 17:46 UTC+1).
# Match the papers not accepted at ICLR 2021-2026 to papers accepted later (abstract, title, authors).
# Reads: accepted_pool.pkl, audit_tab.pkl.  Writes: audit_pub.pkl, audit_tab.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, pickle, math, collections, time
import numpy as np, pandas as pd
import scipy.sparse as sp
D = "/home/claude/data"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); t0 = time.time()
TAB = pickle.load(open(os.path.join(CACHE, "audit_tab.pkl"), "rb"))["TAB"]
POOL = pickle.load(open(os.path.join(CACHE, "accepted_pool.pkl"), "rb"))
MAIN = {"poster", "oral", "spotlight", "top-5%", "top-25%", "notable-top-5%", "notable-top-25%"}
POOL = [p for p in POOL if not (p["venue"] == "iclr" and p["status"].lower() not in MAIN)]
print("lista de aceptados (sin talleres de ICLR):", len(POOL), "| ICLR por año:", dict(sorted(collections.Counter(p["year"] for p in POOL if p["venue"] == "iclr").items())))
def fnum(x):
    try: return float(x)
    except Exception: return None
def norm(t): return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
FILES = {2021: "paperlists/repo/iclr/iclr2021.json", 2022: "paperlists/repo/iclr/iclr2022.json", 2023: "paperlists/repo/iclr/iclr2023.json", 2024: "paperlists/repo/iclr/iclr2024.json",
         2025: "paperlists/iclr2025_lfs.json", 2026: "paperlists/iclr2026_lfs.json"}
DOC = {}
for y, f in FILES.items():
    DOC[y] = {p.get("id"): dict(title=p.get("title") or "", abstract=p.get("abstract") or "", status=p.get("status") or "",
                                authors={a.strip().lower() for a in (p.get("author") or "").replace(",", ";").split(";") if a.strip()})
              for p in json.load(open(f"{D}/{f}", encoding="utf-8"))}
def revs_of(path):
    out = {}
    for p in json.load(open(path, encoding="utf-8")):
        r = p.get("rating") or ""; ids = (p.get("reviewers") or "").split(";") if p.get("reviewers") else []
        rs = [fnum(x) for x in r.split(";")] if r else []
        out[p.get("id")] = dict(zip(ids, rs)) if len(ids) == len(rs) else {}
    return out
a26 = revs_of(f"{D}/snap/iclr2026_1112.json"); b26 = revs_of(f"{D}/snap/iclr2026_1126.json"); rows = []
for i, a in a26.items():
    b = b26.get(i, {}); k = [r for r in a if r in b and a[r] is not None and b[r] is not None]
    if len(k) >= 3 and i in DOC[2026]:
        rows.append(dict(id=i, m0=np.mean([a[r] for r in k]), m1=np.mean([b[r] for r in k]), n0=len(k), n1=len(k), status=DOC[2026][i]["status"]))
SRC = dict(TAB); SRC[2026] = pd.DataFrame(rows).set_index("id")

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
    M = sp.csr_matrix((v, (r, ci)), shape=(N, len(vocab)), dtype=np.float32)
    nrm = np.sqrt(M.multiply(M).sum(axis=1)).A1; nrm[nrm == 0] = 1; M = sp.diags((1 / nrm).astype(np.float32)) @ M
    return M[:len(texts_a)].tocsr(), M[len(texts_a):].tocsr()

out = []
for y in (2021, 2022, 2023, 2024, 2025, 2026):
    T = SRC[y]; T = T[T.status.isin(["Reject", "Withdraw"]) & (T.n0 >= 3) & (T.n0 == T.n1)]
    src = list(T.index)
    tg = [p for p in POOL if (p["year"] in (y, y + 1, y + 2)) and not (p["venue"] in ("iclr", "aaai") and p["year"] == y)]
    tit = collections.defaultdict(list)
    for k, p in enumerate(tg):
        nt = norm(p["title"])
        if len(nt) >= 20: tit[nt].append(k)
    A, Bm = tfidf([DOC[y][i]["title"] + ". " + DOC[y][i]["abstract"] for i in src], [p["title"] + ". " + p["abstract"] for p in tg]); Bt = Bm.T.tocsr()
    for s in range(0, len(src), 300):
        Sm = (A[s:s + 300] @ Bt).toarray(); best = Sm.argmax(axis=1); bv = Sm[np.arange(Sm.shape[0]), best]
        for k in range(len(best)):
            i = src[s + k]; au = DOC[y][i]["authors"]; j = int(best[k]); cos = float(bv[k])
            ex = tit.get(norm(DOC[y][i]["title"]), [])
            shared = len(au & tg[j]["authors"]) if cos >= 0.35 else 0
            ex_shared = max([len(au & tg[e]["authors"]) for e in ex], default=0)
            out.append(dict(year=y, id=i, cos=cos, venue=tg[j]["venue"], vyear=tg[j]["year"], have_auth=bool(au) and bool(tg[j]["authors"]), shared=shared,
                            exact=len(ex) > 0, exact_shared=ex_shared, exact_venue=tg[ex[0]]["venue"] if ex else "", exact_vyear=tg[ex[0]]["year"] if ex else 0,
                            m0=T.m0[i], m1=T.m1[i], status=T.status[i]))
    print(f"ICLR {y}: no aceptados {len(src)}; lista de destino {len(tg)}; ({time.time()-t0:.0f} s)")
M = pd.DataFrame(out)
M["band"] = pd.cut(M.cos, [0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.01], right=False)
print("\nValidación: proporción con algún autor en común, por tramo de parecido (solo pares con autores en ambos lados)")
print(M[M.have_auth & (M.cos >= 0.35)].groupby("band", observed=True).agg(n=("shared", "size"), con_autor_comun=("shared", lambda s: float(np.mean(s > 0)))).round(3).to_string())
print("título idéntico:", int(M.exact.sum()), "| de ellos con autor en común:", int((M.exact & (M.exact_shared > 0)).sum()))
pickle.dump({"M": M, "sd0": {y: SRC[y][SRC[y].n0 >= 3].m0.std() for y in SRC}}, open(os.path.join(CACHE, "audit_pub.pkl"), "wb"), protocol=4)
print("guardado .cache/audit_pub.pkl")
