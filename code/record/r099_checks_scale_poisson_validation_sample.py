# Record of the analysis, cell 99 of the notebook (2026-12-20 09:01 UTC+1).
# Rating scale per edition, later acceptance with controls, count model with controls; first validation sample.
# Reads: public sources, openalex_final_join.pkl, audit_res4.pkl, controls_v14.pkl, accepted_pool.pkl.  Writes: paper_numbers_v14_more.json, match_sample_v14.txt.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, json, time, re, collections
import numpy as np, pandas as pd
import scipy.sparse as sp
C = os.path.join(os.environ["CS_WORKDIR"], ".cache"); D = "/home/claude/data/paperlists"; t0 = time.time()
FILES = {2021: "repo/iclr/iclr2021.json", 2022: "repo/iclr/iclr2022.json", 2023: "repo/iclr/iclr2023.json", 2024: "repo/iclr/iclr2024.json", 2025: "iclr2025_lfs.json"}
W = {}; DOC = {}
# ---- 1. the rating scale in each edition (final ratings on display) and the number of reviews per paper
sc = {}
for y, f in FILES.items():
    vals = collections.Counter(); nrev = []; d = {}
    for p in json.load(open(f"{D}/{f}", encoding="utf-8")):
        r = (p.get("rating") or p.get("recommendation") or ""); rs = [x for x in r.split(";") if x.strip()]
        for x in rs:
            try: vals[float(x)] += 1
            except Exception: pass
        if rs: nrev.append(len(rs))
        d[p.get("id")] = dict(title=p.get("title") or "", abstract=p.get("abstract") or "", authors={a.strip().lower() for a in (p.get("author") or "").replace(",", ";").split(";") if a.strip()})
    DOC[y] = d; tot = sum(vals.values()); sc[str(y)] = {"values": {str(k): round(100 * v / tot, 1) for k, v in sorted(vals.items())}, "reviews_per_paper": {"min": int(min(nrev)), "median": float(np.median(nrev)), "p5": float(np.percentile(nrev, 5)), "p95": float(np.percentile(nrev, 95))}}
    print(y, "ratings in use (% of reviews):", sc[str(y)]["values"], "| reviews per paper:", sc[str(y)]["reviews_per_paper"])
W["scale"] = sc
# ---- samples and controls (controls without duplicates)
J = pickle.load(open(os.path.join(C, "openalex_final_join.pkl"), "rb")); j, t5 = J["j"].copy(), J["t5"].copy(); M = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb"))["M"]; K = pd.read_pickle(os.path.join(C, "controls_v14.pkl")).drop_duplicates(["year", "id"])
for df in (j, t5): df["acc"] = (df.status != "Reject").astype(int); df["m1"] = df.m0 + df.d; df["b"] = np.round(df.m1 / 0.25).astype(int); df["oa_n"] = df.cited_sum.fillna(0).astype(float)
cols = ["id", "year", "status", "acc", "m0", "d", "m1", "oa", "oa_n", "b"]; ALL = pd.concat([j[cols], t5[cols]], ignore_index=True).merge(K, on=["year", "id"], how="left")
Mp = M[M.year <= 2025].copy(); Mp["pubf"] = Mp["pub"].astype(float); Mp["b"] = np.round((Mp.m0 + Mp.d) / 0.25).astype(int); Mp = Mp.merge(K, on=["year", "id"], how="left"); print("samples:", len(ALL), len(Mp), "| controls missing:", int(ALL.topic.isna().sum()), int(Mp.topic.isna().sum()))
hi = {2021: 7.0, 2022: 6.75, 2023: 6.75, 2024: 7.0, 2025: 7.0}; lo = {2021: 5.0, 2022: 4.75, 2023: 4.75, 2024: 4.75, 2025: 4.75}
ALL["safe"] = (ALL.acc == 1) & (ALL.b >= ALL.year.map(hi) / 0.25); ALL["far"] = (ALL.acc == 0) & (ALL.b <= ALL.year.map(lo) / 0.25)
CT = ["lna", "lrec", "top20", "has_us", "has_cn", "has_prof", "has_inst"]
def design(df, xcols, spec):
    Wm = [df[xcols].values.astype(float)]
    if spec in ("both", "light"): Wm.append(df[CT].fillna(0).values.astype(float)); code = pd.factorize((df.year.astype(str) + "_" if spec == "both" else "") + df.topic.astype(str))[0]; Dm = np.zeros((len(df), code.max() + 1)); Dm[np.arange(len(df)), code] = 1.0; Wm.append(Dm[:, 1:] if spec == "light" else Dm)
    return np.column_stack(Wm)
def fit(y, X, g, k):
    n = len(y); ng = g.max() + 1; G = sp.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, ng)); cnt = np.maximum(np.asarray(G.sum(0)).ravel(), 1.0); Xd = X - G @ ((G.T @ X) / cnt[:, None]); yd = y - G @ ((G.T @ y) / cnt)
    return np.linalg.lstsq(Xd.T @ Xd, Xd.T @ yd, rcond=1e-10)[0][:k]
def boot_ix(df, rng):
    yrs = df.year.values; return np.concatenate([rng.choice(a, len(a)) for a in [np.flatnonzero(yrs == v) for v in np.unique(yrs)]])
def run(df, ycol, xcols, gcols, spec, reps=300, seed=17):
    df = df.reset_index(drop=True); X = design(df, xcols, spec); y = df[ycol].values.astype(float); g = pd.factorize(pd.MultiIndex.from_frame(df[gcols].astype(str)))[0]; k = len(xcols); b = fit(y, X, g, k); rng = np.random.default_rng(seed)
    bs = np.array([fit(y[i], X[i], g[i], k) for i in (boot_ix(df, rng) for _ in range(reps))]); q = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]; out = {"n": len(df)} | {c: [round(float(b[i]), 4)] + q(bs[:, i]) for i, c in enumerate(xcols)}
    if k == 2: out["lam"] = [round(float(b[1] / b[0]), 3)] + q(bs[:, 1] / bs[:, 0])
    return out, (bs[:, 1] / bs[:, 0] if k == 2 else None)
# ---- 2. later acceptance with controls
W["later"] = {}
for lab, df in (("not_accepted", Mp), ("rejected", Mp[Mp.status == "Reject"])):
    W["later"][lab] = {spec: {"value": run(df, "pubf", ["m0", "d"], ["year", "status"], spec)[0], "equal_final": run(df, "pubf", ["d"], ["year", "status", "b"], spec)[0]["d"]} for spec in ("none", "both")}
    print("later acceptance,", lab, json.dumps(W["later"][lab]), "(%.0f s)" % (time.time() - t0))
# ---- 3. accepted against rejected, with controls: is the value of a gained point different?
W["contrast_with_controls"] = {}
for lab, A, R in (("all", ALL[ALL.acc == 1], ALL[ALL.acc == 0]), ("far_from_the_bar", ALL[ALL.safe], ALL[ALL.far])):
    ra, la = run(A, "oa", ["m0", "d"], ["year", "status"], "both", seed=5); rr, lr = run(R, "oa", ["m0", "d"], ["year", "status"], "both", seed=6); dif = lr - la
    W["contrast_with_controls"][lab] = {"accepted": ra["lam"], "rejected": rr["lam"], "difference": [round(float(rr["lam"][0] - ra["lam"][0]), 3)] + [round(float(x), 3) for x in np.percentile(dif, [2.5, 97.5])], "revised_point_accepted": ra["d"], "revised_point_rejected": rr["d"]}
    print("contrast with controls,", lab, json.dumps(W["contrast_with_controls"][lab]), "(%.0f s)" % (time.time() - t0))
# ---- 4. count model at equal final score: no controls, and authors plus forty topics
def cpois(y, X, g):
    ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); keep = tot[g] > 0; y, X, g = y[keep], X[keep], pd.factorize(g[keep])[0]; ng = g.max() + 1; tot = np.bincount(g, weights=y, minlength=ng); b = np.zeros(X.shape[1]); n = len(y); G = sp.csr_matrix((np.ones(n), (np.arange(n), g)), shape=(n, ng))
    for _ in range(80):
        e = np.exp(np.clip(X @ b, -30, 30)); mu = tot[g] * e / (G.T @ e)[g]; Xm = X * mu[:, None]; S_ = G.T @ Xm; H = X.T @ Xm - (S_ / tot[:, None]).T @ S_; step = np.linalg.lstsq(H, X.T @ (y - mu), rcond=1e-10)[0]; step = np.clip(step, -1, 1); b = b + step
        if np.max(np.abs(step)) < 1e-7: break
    return b
def prun(df, spec, reps=200, seed=41):
    df = df.reset_index(drop=True); X = design(df, ["d"], spec); y = df.oa_n.values; g = pd.factorize(pd.MultiIndex.from_frame(df[["year", "status", "b"]].astype(str)))[0]; b = cpois(y, X, g)[0]; rng = np.random.default_rng(seed)
    bs = [cpois(y[i], X[i], g[i])[0] for i in (boot_ix(df, rng) for _ in range(reps))]; return [round(float(b), 4)] + [round(float(x), 4) for x in np.nanpercentile(bs, [2.5, 97.5])]
W["poisson_equal_final"] = {}
for lab, df in (("accepted", ALL[ALL.acc == 1]), ("rejected", ALL[ALL.acc == 0]), ("all", ALL)):
    W["poisson_equal_final"][lab] = {"none": prun(df, "none"), "light": prun(df, "light")}; print("count model,", lab, W["poisson_equal_final"][lab], "(%.0f s)" % (time.time() - t0))
# share of all citations held by the most cited papers (why the count model is imprecise)
a = ALL[ALL.acc == 1].oa_n.sort_values(ascending=False); W["concentration"] = {"top1pct_share_accepted": round(100 * float(a.head(int(0.01 * len(a))).sum() / a.sum()), 1)}; print("share of citations of accepted papers held by the top 1%:", W["concentration"])
json.dump(W, open(os.path.join(C, "paper_numbers_v14_more.json"), "w"), indent=1); print("saved numbers (%.0f s)" % (time.time() - t0))
# ---- 5. a sample of matches to later venues, to be read by eye
POOL = pickle.load(open(os.path.join(C, "accepted_pool.pkl"), "rb")); MAIN = {"poster", "oral", "spotlight", "top-5%", "top-25%", "notable-top-5%", "notable-top-25%"}; POOL = [p for p in POOL if not (p["venue"] == "iclr" and p["status"].lower() not in MAIN)]
byvy = collections.defaultdict(list)
for p in POOL: byvy[(p["venue"], p["year"])].append(p)
tok = re.compile(r"[a-z0-9]+")
def vec(t): return collections.Counter(w for w in tok.findall(t.lower()) if len(w) > 2)
def cos(a, b):
    num = sum(v * b.get(k, 0) for k, v in a.items()); return num / (np.sqrt(sum(v * v for v in a.values())) * np.sqrt(sum(v * v for v in b.values())) + 1e-12)
Mq = M[M.year <= 2025]; print("matched (later accepted):", int(Mq["pub"].sum()), "| by rule: similar text and shared author", int(((Mq.cos >= 0.55) & (Mq["pub"] == 1)).sum()), "| same title only", int(((Mq.cos < 0.55) & (Mq["pub"] == 1)).sum()), "| not matched with best similarity 0.45-0.55:", int(((Mq["pub"] == 0) & (Mq.cos >= 0.45) & (Mq.cos < 0.55)).sum()), "| not matched, similarity >= 0.55 (no shared author):", int(((Mq["pub"] == 0) & (Mq.cos >= 0.55)).sum()))
rng = np.random.default_rng(2026); lines = []
def describe(row, tag):
    y, i = int(row.year), row.id; d = DOC[y].get(i); cands = byvy.get((row.venue, int(row.vyear)), []) if pd.notna(row.vyear) else []
    if d is None or not cands: return f"{tag} | {y} {i} | no candidates found again"
    v = vec(d["title"] + ". " + d["abstract"]); best = max(cands, key=lambda p: cos(v, vec(p["title"] + ". " + p["abstract"]))); c = cos(v, vec(best["title"] + ". " + best["abstract"])); sh = len(d["authors"] & best["authors"])
    return f"{tag} | ICLR {y} -> {row.venue} {int(row.vyear)} | sim {c:.2f} (recorded {row.cos:.2f}) | shared authors {sh} of {len(d['authors'])}\n      A: {d['title'][:110]}\n      B: {best['title'][:110]}"
S1 = Mq[Mq["pub"] == 1].sample(100, random_state=1); S2 = Mq[(Mq["pub"] == 0) & (Mq.cos >= 0.45) & (Mq.cos < 0.55)].sample(60, random_state=2); S3 = Mq[(Mq["pub"] == 0) & (Mq.cos >= 0.55)]; S3 = S3.sample(min(40, len(S3)), random_state=3)
for k, (tag, S) in enumerate((("MATCHED", S1), ("NEAR-MISS (similarity 0.45-0.55, not matched)", S2), ("SIMILAR BUT NOT MATCHED (similarity >= 0.55)", S3))):
    lines.append(f"===== {tag}: {len(S)} cases")
    for n_, (_, row) in enumerate(S.iterrows()): lines.append(f"[{n_+1}] " + describe(row, tag.split(' ')[0]))
open(os.path.join(C, "match_sample_v14.txt"), "w", encoding="utf-8").write("\n".join(lines)); print("sample written:", len(lines), "lines (%.0f s)" % (time.time() - t0))
