# Record of the analysis, cell 8 of the notebook (2026-12-18 17:43 UTC+1).
# Second yardstick: rejected papers resubmitted to the next ICLR.
# Reads: audit_tab.pkl, public sources.  Writes: audit_res3.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, re, pickle, math, collections
import numpy as np, pandas as pd
D = "/home/claude/data"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
c = pickle.load(open(os.path.join(CACHE, "audit_tab.pkl"), "rb")); TAB, META = c["TAB"], c["PLmeta"]
rng = np.random.default_rng(11)
def fnum(x):
    try: return float(x)
    except Exception: return None
def norm(t): return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
def toks(t): return set(w for w in norm(t).split() if len(w) > 3)

# ---- tablas de 2026 y 2027 (título, notas iniciales, estado)
def snap(path):
    rows = {}
    for p in json.load(open(path, encoding="utf-8")):
        r = p.get("rating") or ""; ids = (p.get("reviewers") or "").split(";") if p.get("reviewers") else []
        rs = [fnum(x) for x in r.split(";")] if r else []
        rows[p.get("id")] = dict(title=p.get("title") or "", abstract=p.get("abstract") or "", status=p.get("status") or "", revs=dict(zip(ids, rs)) if len(ids) == len(rs) else {})
    return rows
s26a = snap(f"{D}/snap/iclr2026_1112.json"); s26b = snap(f"{D}/snap/iclr2026_1126.json"); s26f = snap(f"{D}/paperlists/iclr2026_lfs.json"); s27 = snap(f"{D}/snap/iclr2027_1106.json")
rows = []
for i, a in s26a.items():
    b = s26b.get(i); f = s26f.get(i)
    if b is None or f is None: continue
    k = [r for r in a["revs"] if r in b["revs"] and a["revs"][r] is not None and b["revs"][r] is not None]
    if len(k) < 3: continue
    rows.append(dict(id=i, year=2026, m0=np.mean([a["revs"][r] for r in k]), m1=np.mean([b["revs"][r] for r in k]), n0=len(k), n1=len(k), status=f["status"]))
T26 = pd.DataFrame(rows).set_index("id")
title = {y: META[y].title.to_dict() for y in META}; abstr = {y: META[y].abstract.to_dict() for y in META}
title[2026] = {i: v["title"] for i, v in s26f.items()}; abstr[2026] = {i: v["abstract"] for i, v in s26f.items()}
title[2027] = {i: v["title"] for i, v in s27.items()}; abstr[2027] = {i: v["abstract"] for i, v in s27.items()}
# nota inicial del comité nuevo, tipificada dentro de su año
fresh = {y: TAB[y][TAB[y].n0 >= 3].m0 for y in (2022, 2023, 2024, 2025)}
fresh[2026] = T26.m0
f27 = {i: [x for x in v["revs"].values() if x is not None] for i, v in s27.items()}
fresh[2027] = pd.Series({i: np.mean(v) for i, v in f27.items() if len(v) >= 3})
Z = {y: (s - s.mean()) / s.std() for y, s in fresh.items()}
SRC = dict(TAB); SRC[2026] = T26

pairs = []
for y in (2021, 2022, 2023, 2024, 2025, 2026):
    T = SRC[y]; T = T[T.status.isin(["Reject", "Withdraw"]) & (T.n0 >= 3) & (T.n0 == T.n1)]
    nxt = collections.defaultdict(list)
    for i, t in title[y + 1].items():
        k = norm(t)
        if len(k) >= 20: nxt[k].append(i)
    n_amb = 0
    for i, r in T.iterrows():
        k = norm(title[y].get(i, ""))
        if len(k) < 20 or k not in nxt: continue
        if len(nxt[k]) != 1: n_amb += 1; continue
        j = nxt[k][0]
        if j not in Z[y + 1].index: continue
        a, b = toks(abstr[y].get(i, "")), toks(abstr[y + 1].get(j, ""))
        jac = len(a & b) / max(len(a | b), 1)
        pairs.append(dict(year=y, id=i, id_next=j, m0=r.m0, m1=r.m1, d=r.m1 - r.m0, status=r.status, z=Z[y + 1][j], jac=jac))
    sub = [p for p in pairs if p["year"] == y]
    print(f"ICLR {y} -> {y+1}: no aceptados con panel >=3: {len(T)}; reaparecen con el mismo título {len(sub)} (ambiguos descartados {n_amb}); "
          f"solapamiento mediano de resúmenes {np.median([p['jac'] for p in sub]) if sub else float('nan'):.2f}; con alguna subida {sum(p['d'] > 1e-9 for p in sub)}")
Q = pd.DataFrame(pairs); Q = Q[Q.jac >= 0.15]
print("pares tras exigir solapamiento de resúmenes >= 0,15:", len(Q), "| por año:", Q.groupby("year").size().to_dict())

def within(df, ycol, xcols, gcols, B=600):
    g = df.groupby(gcols, sort=False).ngroup().values; Zm = df[[ycol] + xcols].values.astype(float)
    def est(idx):
        ZZ = Zm[idx]; Zd = ZZ - pd.DataFrame(ZZ).groupby(g[idx]).transform("mean").values
        return np.linalg.lstsq(Zd[:, 1:], Zd[:, 0], rcond=None)[0]
    b = est(np.arange(len(df))); bs = np.array([est(rng.integers(0, len(df), len(df)))[0] for _ in range(B)])
    return b[0], np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def ratio(df, B=600):
    df = df.copy()
    X = np.column_stack([pd.get_dummies(df.year).values.astype(float), df.m0s.values, df.ds.values]); yv = df.z.values
    b = np.linalg.lstsq(X, yv, rcond=None)[0]; bs = []
    for _ in range(B):
        i = rng.integers(0, len(df), len(df)); q = np.linalg.lstsq(X[i], yv[i], rcond=None)[0]; bs.append(q[-1] / q[-2])
    return b[-2], b[-1], b[-1] / b[-2], np.percentile(bs, 2.5), np.percentile(bs, 97.5)
# notas del año de origen en desviaciones típicas de la nota inicial de ese año (las escalas cambian entre años)
sd0 = {y: SRC[y][SRC[y].n0 >= 3].m0.std() for y in SRC}
Q["m0s"] = Q.apply(lambda r: r.m0 / sd0[r.year], axis=1); Q["ds"] = Q.apply(lambda r: r.d / sd0[r.year], axis=1); Q["m1s"] = Q.m0s + Q.ds
Q["bin"] = np.floor(Q.m1s / 0.25); Q["bin0"] = np.floor(Q.m0s / 0.25)

print("\n=== Comité nuevo del año siguiente: nota inicial tipificada ~ nota inicial y cambio del año de origen")
for name, df in [("2021-2025 -> año siguiente (ciclos completos)", Q[Q.year <= 2025]), ("2026 -> 2027 (cambios borrados)", Q[Q.year == 2026]), ("todos", Q)]:
    b0, bd, lam, lo, hi = ratio(df)
    th, tlo, thi = within(df, "z", ["ds"], ["year", "bin", "status"]); ka, klo, khi = within(df, "z", ["ds"], ["year", "bin0", "status"])
    print(f"{name}: n={len(df)}\n   coef. inicial {b0:.3f}, coef. cambio {bd:.3f} -> lambda {lam:.2f} [IC95 {lo:.2f}, {hi:.2f}]"
          f"\n   a igual nota FINAL: theta = {th:+.3f} [IC95 {tlo:+.3f}, {thi:+.3f}]   |   a igual nota INICIAL: kappa = {ka:+.3f} [IC95 {klo:+.3f}, {khi:+.3f}]")
for y in sorted(Q.year.unique()):
    df = Q[Q.year == y]
    if len(df) < 80: print(f"   {y}: n={len(df)} (pocos casos)"); continue
    b0, bd, lam, lo, hi = ratio(df, B=400); print(f"   {y} -> {y+1}: n={len(df):4d}  lambda {lam:5.2f} [IC95 {lo:5.2f}, {hi:5.2f}]")
pickle.dump({"Q": Q}, open(os.path.join(CACHE, "audit_res3.pkl"), "wb"), protocol=4)
