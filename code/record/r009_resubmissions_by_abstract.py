# Record of the analysis, cell 9 of the notebook (2026-12-18 17:43 UTC+1).
# Larger resubmission sample, matched by similarity of abstracts; validation of the matches.
# Reads: audit_tab.pkl, public sources.  Writes: audit_match.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, pickle, math, collections, time
import numpy as np, pandas as pd
import scipy.sparse as sp
D = "/home/claude/data"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
c = pickle.load(open(os.path.join(CACHE, "audit_tab.pkl"), "rb")); TAB = c["TAB"]
rng = np.random.default_rng(13); t0 = time.time()
def fnum(x):
    try: return float(x)
    except Exception: return None
FILES = {2021: "paperlists/repo/iclr/iclr2021.json", 2022: "paperlists/repo/iclr/iclr2022.json", 2023: "paperlists/repo/iclr/iclr2023.json", 2024: "paperlists/repo/iclr/iclr2024.json",
         2025: "paperlists/iclr2025_lfs.json", 2026: "paperlists/iclr2026_lfs.json", 2027: "snap/iclr2027_1106.json"}
DOC = {}
for y, f in FILES.items():
    d = {}
    for p in json.load(open(f"{D}/{f}", encoding="utf-8")):
        r = p.get("rating") or p.get("recommendation") or ""; ids = (p.get("reviewers") or "").split(";") if p.get("reviewers") else []
        rs = [fnum(x) for x in r.split(";")] if r else []
        d[p.get("id")] = dict(text=(p.get("title") or "") + ". " + (p.get("abstract") or ""), status=p.get("status") or "",
                              authors={a.strip().lower() for a in (p.get("author") or "").split(";") if a.strip()}, revs=dict(zip(ids, rs)) if len(ids) == len(rs) else {})
    DOC[y] = d
print("cargado", {y: len(v) for y, v in DOC.items()}, f"({time.time()-t0:.0f} s)")
# tabla de 2026: nota inicial (12-nov-2025) y estado de la víspera (26-nov-2025)
def revs_of(path):
    out = {}
    for p in json.load(open(path, encoding="utf-8")):
        r = p.get("rating") or ""; ids = (p.get("reviewers") or "").split(";") if p.get("reviewers") else []
        rs = [fnum(x) for x in r.split(";")] if r else []
        out[p.get("id")] = dict(zip(ids, rs)) if len(ids) == len(rs) else {}
    return out
a26 = revs_of(f"{D}/snap/iclr2026_1112.json"); b26 = revs_of(f"{D}/snap/iclr2026_1126.json")
rows = []
for i, a in a26.items():
    b = b26.get(i, {}); k = [r for r in a if r in b and a[r] is not None and b[r] is not None]
    if len(k) >= 3 and i in DOC[2026]:
        rows.append(dict(id=i, m0=np.mean([a[r] for r in k]), m1=np.mean([b[r] for r in k]), n0=len(k), n1=len(k), status=DOC[2026][i]["status"]))
SRC = dict(TAB); SRC[2026] = pd.DataFrame(rows).set_index("id")
fresh = {y: TAB[y][TAB[y].n0 >= 3].m0 for y in (2022, 2023, 2024, 2025)}; fresh[2026] = SRC[2026].m0
fresh[2027] = pd.Series({i: np.mean([x for x in v["revs"].values() if x is not None]) for i, v in DOC[2027].items() if sum(x is not None for x in v["revs"].values()) >= 3})
Z = {y: (s - s.mean()) / s.std() for y, s in fresh.items()}

tok = re.compile(r"[a-z]{3,}")
def tfidf(texts_a, texts_b):
    docs = [collections.Counter(tok.findall(t.lower())) for t in texts_a + texts_b]
    df = collections.Counter(w for d in docs for w in d); N = len(docs)
    vocab = {w: j for j, w in enumerate(w for w, c_ in df.items() if 2 <= c_ <= 0.10 * N)}
    r, cidx, v = [], [], []
    for i, d in enumerate(docs):
        for w, f in d.items():
            j = vocab.get(w)
            if j is not None:
                r.append(i); cidx.append(j); v.append((1 + math.log(f)) * math.log(N / df[w]))
    M = sp.csr_matrix((v, (r, cidx)), shape=(N, len(vocab)), dtype=np.float32)
    nrm = np.sqrt(M.multiply(M).sum(axis=1)).A1; nrm[nrm == 0] = 1
    M = sp.diags(1 / nrm) @ M
    return M[:len(texts_a)].tocsr(), M[len(texts_a):].tocsr()

pairs = []
for y in (2021, 2022, 2023, 2024, 2025, 2026):
    T = SRC[y]; T = T[T.status.isin(["Reject", "Withdraw"]) & (T.n0 >= 3) & (T.n0 == T.n1)]
    src = [i for i in T.index if len(DOC[y].get(i, {}).get("text", "")) > 200]
    tgt = [j for j in Z[y + 1].index if j in DOC[y + 1] and len(DOC[y + 1][j]["text"]) > 200]
    A, Bm = tfidf([DOC[y][i]["text"] for i in src], [DOC[y + 1][j]["text"] for j in tgt]); Bt = Bm.T.tocsr()
    for s in range(0, len(src), 400):
        Sm = (A[s:s + 400] @ Bt).toarray()
        best = Sm.argmax(axis=1); bv = Sm[np.arange(Sm.shape[0]), best]; Sm[np.arange(Sm.shape[0]), best] = -1; second = Sm.max(axis=1)
        for k in range(len(best)):
            if bv[k] >= 0.35:
                i, j = src[s + k], tgt[best[k]]; au_i, au_j = DOC[y][i]["authors"], DOC[y + 1][j]["authors"]
                pairs.append(dict(year=y, id=i, id_next=j, cos=float(bv[k]), second=float(second[k]), have_auth=bool(au_i) and bool(au_j), shared=len(au_i & au_j),
                                  m0=T.m0[i], m1=T.m1[i], d=T.m1[i] - T.m0[i], status=T.status[i], z=Z[y + 1][j]))
    print(f"{y}->{y+1}: origen {len(src)}, destino {len(tgt)}, candidatos con coseno>=0,35: {sum(p['year']==y for p in pairs)} ({time.time()-t0:.0f} s)")
C = pd.DataFrame(pairs)
# un destino no puede corresponder a dos orígenes: nos quedamos con el de mayor parecido
C = C.sort_values("cos", ascending=False).drop_duplicates(["year", "id_next"]).sort_index()
print("\nValidación con autores (pares donde ambos años tienen autores visibles): proporción con algún autor en común, por tramo de parecido")
C["band"] = pd.cut(C.cos, [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.01], right=False)
va = C[C.have_auth].groupby("band", observed=True).agg(n=("shared", "size"), con_autor_comun=("shared", lambda s: float(np.mean(s > 0))))
print(va.round(3).to_string())
print("\npares por año y tramo:"); print(C.groupby(["year", "band"], observed=True).size().unstack(fill_value=0).to_string())
pickle.dump({"C": C, "sd0": {y: SRC[y][SRC[y].n0 >= 3].m0.std() for y in SRC}}, open(os.path.join(CACHE, "audit_match.pkl"), "wb"), protocol=4)
