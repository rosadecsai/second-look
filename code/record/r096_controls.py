# Record of the analysis, cell 96 of the notebook (2026-12-20 08:44 UTC+1).
# Controls per paper: topic (40 clusters per edition), team size, the authors' record and institutions.
# Reads: public sources.  Writes: controls_v14.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, pickle, collections, time
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
D = "/home/claude/data/paperlists"; C = os.path.join(os.environ["CS_WORKDIR"], ".cache"); t0 = time.time()
FILES = {2021: "repo/iclr/iclr2021.json", 2022: "repo/iclr/iclr2022.json", 2023: "repo/iclr/iclr2023.json", 2024: "repo/iclr/iclr2024.json", 2025: "iclr2025_lfs.json"}
VEN = ["icml", "nips", "iclr", "aaai", "aistats", "uai", "cvpr", "iccv", "eccv", "acl", "emnlp", "naacl", "kdd", "www", "ijcai", "corl", "colt", "acmmm", "wacv", "colm"]
BAD = ("reject", "withdraw", "desk", "active", "unknown")
names = lambda s: [x.strip().lower() for x in (s or "").replace(",", ";").split(";") if x.strip()]
# ---- accepted papers per author name and year at the twenty venues, 2016-2024 (the record that precedes each edition)
REC = collections.defaultdict(collections.Counter); nfiles = 0
for v in VEN:
    for y in range(2016, 2025):
        f = f"{D}/repo/{v}/{v}{y}.json"
        if not os.path.exists(f): continue
        try: data = json.load(open(f, encoding="utf-8"))
        except Exception: continue
        nfiles += 1
        for p in data:
            st = (p.get("status") or "").lower()
            if any(b in st for b in BAD) or (v == "iclr" and "workshop" in st): continue
            for a in set(names(p.get("author"))): REC[a][y] += 1
print("venue-year files read:", nfiles, "| author names with an accepted paper 2016-2024:", len(REC), f"({time.time()-t0:.0f} s)")
rows = []
for y, f in FILES.items():
    for p in json.load(open(f"{D}/{f}", encoding="utf-8")):
        au = names(p.get("author")); recs = [sum(REC[a][yy] for yy in range(y - 5, y)) for a in au] if au else []
        inst = [x.strip() for x in (p.get("aff_unique_norm") or "").split(";") if x.strip()]; ctry = (p.get("aff_country_unique") or ""); pos = (p.get("position") or "").lower()
        rows.append(dict(year=y, id=p.get("id"), n_auth=len(au), rec_max=max(recs) if recs else np.nan, rec_first=recs[0] if recs else np.nan, inst=inst, has_us=int("United States" in ctry), has_cn=int("China" in ctry), has_ctry=int(bool(ctry.strip())),
                         has_prof=int("professor" in pos), has_pos=int(bool(pos.strip(" ;"))), area=(p.get("primary_area") or "").strip().lower(), text=(p.get("title") or "") + ". " + (p.get("abstract") or "")))
K = pd.DataFrame(rows); print("ICLR submissions read:", len(K), "| with authors:", int((K.n_auth > 0).sum()), "| with institution:", int(K.inst.map(len).gt(0).sum()), "| with primary area by year:", K[K.area != ""].groupby("year").size().to_dict())
# ---- topic clusters from title and abstract (TF-IDF, 80 latent dimensions, 40 clusters), fitted on all submissions
tok = re.compile(r"[a-z][a-z0-9\-]{2,}"); STOP = set("the and for with that this from are our can which have has was were not but its their these those such into over under via using use used based also more most than they them then there here when where what while been being both between each other some any all new show shows shown paper propose proposed approach method methods results result model models learning data".split())
docs = [[w for w in tok.findall(t.lower()) if w not in STOP] for t in K.text]; df = collections.Counter(w for d_ in docs for w in set(d_)); vocab = {w: i for i, w in enumerate(sorted(w for w, c in df.items() if 10 <= c <= 0.25 * len(docs)))}
ri, ci, vv = [], [], []
for i, d_ in enumerate(docs):
    cnt = collections.Counter(w for w in d_ if w in vocab)
    for w, c in cnt.items(): ri.append(i); ci.append(vocab[w]); vv.append((1 + np.log(c)) * np.log(len(docs) / df[w]))
X = sp.csr_matrix((vv, (ri, ci)), shape=(len(docs), len(vocab))); X = sp.diags(1 / np.maximum(np.sqrt(X.multiply(X).sum(1)).A1, 1e-9)) @ X
U, s, Vt = svds(X, k=80, random_state=0); Z = U * s; Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
rng = np.random.default_rng(0); k = 40; cen = Z[rng.choice(len(Z), k, replace=False)]
for it in range(60):
    lab = np.argmax(Z @ cen.T, 1); new = np.vstack([Z[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)]); new = new / np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)
    if np.abs(new - cen).max() < 1e-5: break
    cen = new
K["topic"] = lab; inv = {i: w for w, i in vocab.items()}; print("vocabulary:", len(vocab), "| k-means iterations:", it + 1, "| cluster sizes: min", int(np.bincount(lab).min()), "max", int(np.bincount(lab).max()), f"({time.time()-t0:.0f} s)")
load = cen @ Vt[np.argsort(-s)][:0].T if False else None
for j in (0, 1, 2, 3, 4, 5):   # the words that mark a few clusters, to see that they are topics
    m = np.asarray(X[lab == j].mean(0)).ravel(); print("  cluster", j, int((lab == j).sum()), [inv[i] for i in np.argsort(-m)[:8]])
# ---- institutions: the twenty with most submissions
cnt_inst = collections.Counter(i for l in K.inst for i in set(l)); top20 = [i for i, c in cnt_inst.most_common(20)]; print("top institutions:", top20)
K["top20"] = K.inst.map(lambda l: int(any(i in top20 for i in l))); K["has_inst"] = K.inst.map(lambda l: int(len(l) > 0)); K["lna"] = np.log(K.n_auth.clip(lower=1)); K["lrec"] = np.log1p(K.rec_max.fillna(0)); K["lrec_first"] = np.log1p(K.rec_first.fillna(0))
print(K.groupby("year")[["n_auth", "rec_max", "top20", "has_us", "has_cn", "has_prof", "has_inst"]].mean().round(2).to_string())
K.drop(columns=["text", "inst"]).to_pickle(os.path.join(C, "controls_v14.pkl")); print("saved controls_v14.pkl", K.shape, f"({time.time()-t0:.0f} s)")
