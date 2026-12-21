"""Main estimates (Tables 3, 4 and C.1, Figure 2): value of a gained point
for later acceptance and for citations, with and without controls, and the difference at
equal final score; 1,000 bootstrap replications of papers stratified by edition.  Takes
about five minutes.

Writes output/paper_numbers_v14_final.json and boot_draws_v14.npz.

This is the analysis code as it was run on 20 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import os, json, pickle, time
import numpy as np, pandas as pd, scipy.sparse as sp
C = OUT; t0 = time.time(); B = 1000
A4 = load("audit_res4.pkl"); M5 = A4["M"]; M5 = M5[M5.year <= 2025].copy().reset_index(drop=True)
J = load("openalex_final_join.pkl"); j, t5 = J["j"].copy(), J["t5"].copy()
K = load("controls_v14.pkl").drop_duplicates(["year", "id"]).set_index(["year", "id"])
CT = ["lna", "lrec", "top20", "has_us", "has_cn", "has_prof", "has_inst"]
TABS = load("audit_tab.pkl")["TAB"]
ALLT = pd.concat([t.reset_index().rename(columns={t.reset_index().columns[0]: "id"}).assign(year=y) for y, t in TABS.items()], ignore_index=True)
ALLT["cat"] = np.where(ALLT.status == "Reject", "rejected", np.where(ALLT.status == "Withdraw", "withdrawn", np.where(ALLT.status == "Desk Reject", "desk", "accepted")))
dec = ALLT[ALLT.cat.isin(["accepted", "rejected"])].copy(); dec["b"] = np.round(dec.m1 / 0.25).astype(int)
pa = dec.groupby(["year", "b"]).cat.apply(lambda s: (s == "accepted").mean()); far_key = set(pa[pa < 0.05].index)
isfar = lambda df: np.array([(y, int(round(m / 0.25))) in far_key for y, m in zip(df.year, df.m0 + df.d)])
# later acceptance with looser matching thresholds (sensitivity)
M5["pub45"] = (((M5.cos >= 0.45) & (M5.shared > 0)) | (M5.exact & (M5.exact_shared > 0))).astype(float)
M5["pub35"] = (((M5.cos >= 0.35) & (M5.shared > 0)) | (M5.exact & (M5.exact_shared > 0))).astype(float)
M5 = M5.join(K[CT + ["topic"]], on=["year", "id"]); assert M5[CT + ["topic"]].notna().all().all()
cols = ["year", "id", "status", "m0", "d", "oa"]
CIT = pd.concat([j[cols + ["lc"]], t5[cols]], ignore_index=True); CIT["acc"] = (CIT.status != "Reject").astype(int); CIT["bin"] = np.round((CIT.m0 + CIT.d) / 0.25).astype(int)
CIT = CIT.join(CIT.groupby(["year", "bin"]).acc.mean().rename("rate"), on=["year", "bin"]).join(K[CT + ["topic"]], on=["year", "id"]); assert CIT[CT + ["topic"]].notna().all().all()
CIT = CIT.join(M5.set_index(["year", "id"])[["pub"]], on=["year", "id"])
print("samples: later", len(M5), "share later accepted %.4f | thr 0.45: %.4f | thr 0.35: %.4f" % (M5["pub"].mean(), M5.pub45.mean(), M5.pub35.mean()), "| citations", len(CIT), "accepted", int(CIT.acc.sum()))

def codes(*arrs): return pd.factorize(pd.MultiIndex.from_arrays(arrs))[0]
def make(df, ycols, ctrl, eq):
    n = len(df); year = df.year.values
    g1 = codes(year, df.status.values, np.round((df.m0.values + df.d.values) / 0.25).astype(int)) if eq else codes(year, df.status.values)
    groups = [g1]; X = [df.d.values] if eq else [df.m0.values, df.d.values]
    if ctrl: groups.append(codes(year, df.topic.values)); X += [df[c].values for c in CT]
    Z = np.column_stack([df[c].values for c in ycols] + X).astype(float)
    Ps = [sp.csr_matrix((np.ones(n), (g, np.arange(n))), shape=(g.max() + 1, n)) for g in groups]
    return Z, groups, Ps
ITS = [0]
def solve(Z, w, groups, Ps, q):
    Z = Z.copy()
    for it in range(400):
        mx = 0.0
        for g, P in zip(groups, Ps):
            ws = P @ w; s = P @ (Z * w[:, None]); ok = ws > 0; mu = np.zeros_like(s); mu[ok] = s[ok] / ws[ok][:, None]
            Z -= mu[g]; mx = max(mx, float(np.abs(mu).max()))
        if len(groups) == 1 or mx < 1e-9: break
    ITS[0] = max(ITS[0], it + 1)
    Xw = Z[:, q:] * w[:, None]
    return np.linalg.lstsq(Xw.T @ Z[:, q:], Xw.T @ Z[:, :q], rcond=None)[0]
R, DRAWS = {}, {}
qq = lambda pt, v, k=4: [round(float(pt), k)] + [round(float(x), k) for x in np.percentile(v, [2.5, 97.5])]
def run(name, df, ycols, ctrl, reps=B, seed=11):
    df = df.dropna(subset=ycols).reset_index(drop=True); n = len(df); q = len(ycols); t1 = time.time()
    yrs = df.year.values; strata = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; res = {"n": n, "y": {}}
    for eq in (False, True):
        Z, groups, Ps = make(df, ycols, ctrl, eq); b = solve(Z, np.ones(n), groups, Ps, q); rng = np.random.default_rng(seed); k = 1 if eq else 2; D = np.empty((reps, k, q))
        for r in range(reps):
            w = np.zeros(n)
            for ix in strata: w[ix] = rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)))
            D[r] = solve(Z, w, groups, Ps, q)[:k]
        for c, yc in enumerate(ycols):
            e = res["y"].setdefault(yc, {})
            if eq: e["eq"] = qq(b[0, c], D[:, 0, c])
            else:
                e["b0"] = qq(b[0, c], D[:, 0, c]); e["bD"] = qq(b[1, c], D[:, 1, c]); e["lam"] = qq(b[1, c] / b[0, c], D[:, 1, c] / D[:, 0, c], 3); e["theta"] = qq(b[1, c] - b[0, c], D[:, 1, c] - D[:, 0, c])
        DRAWS[f"{name}|{'both' if ctrl else 'none'}|{'eq' if eq else 'val'}"] = D.astype(np.float32)
    R.setdefault(name, {})["both" if ctrl else "none"] = res
    json.dump(R, open(C + "/paper_numbers_v14_final.json", "w"), indent=1)
    first = res["y"][ycols[0]]; print(f"{name:28s} {'both' if ctrl else 'none'} n {n:6d} | {ycols[0]}: b0 {first['b0']} bD {first['bD']} value {first['lam']} equal-final {first['eq']} | {time.time()-t1:.0f} s (max sweeps {ITS[0]})", flush=True)

rej = M5[M5.status == "Reject"]; A_ = CIT[CIT.acc == 1]; R_ = CIT[CIT.acc == 0]
S = [("later_not_accepted", M5, ["pub", "pub45", "pub35"]), ("later_rejected", rej, ["pub"]), ("later_far_below", rej[isfar(rej)], ["pub"]),
     ("oa_accepted", A_, ["oa"]), ("oa_rejected", R_, ["oa"]), ("oa_far_above", A_[A_.rate >= 0.95], ["oa"]), ("oa_far_below", R_[R_.rate < 0.05], ["oa"]),
     ("oa_all", CIT, ["oa"]), ("all_2021_2024", CIT[CIT.year <= 2024], ["lc", "oa"]), ("oa_all_2025", CIT[CIT.year == 2025], ["oa"]),
     ("accepted_2021_2024", A_[A_.year <= 2024], ["lc", "oa"]), ("rejected_2021_2024", R_[R_.year <= 2024], ["pub", "lc", "oa"]), ("gs_far_below", R_[(R_.rate < 0.05) & (R_.year <= 2024)], ["lc"]),
     ("gs_far_above", A_[(A_.rate >= 0.95) & (A_.year <= 2024)], ["lc"])]
for name, df, ycols in S: run(name, df, ycols, False)
for y in (2021, 2022, 2023, 2024, 2025):
    run(f"later_not_accepted_{y}", M5[M5.year == y], ["pub"], False); run(f"oa_all_{y}", CIT[CIT.year == y], ["oa"], False); run(f"oa_accepted_{y}", A_[A_.year == y], ["oa"], False); run(f"oa_rejected_{y}", R_[R_.year == y], ["oa"], False)
print("---- with controls", flush=True)
for name, df, ycols in S: run(name, df, ycols, True)
# contrasts from independent draws
def contrast(a, b, ctrl, yc_a=0, yc_b=0):
    Da, Db = DRAWS[f"{a}|{ctrl}|val"], DRAWS[f"{b}|{ctrl}|val"]; la, lb = Da[:, 1, yc_a] / Da[:, 0, yc_a], Db[:, 1, yc_b] / Db[:, 0, yc_b]
    pa_, pb_ = R[a][ctrl]["y"], R[b][ctrl]["y"]; ka, kb = list(pa_)[yc_a], list(pb_)[yc_b]
    return {"lam_diff": qq(pb_[kb]["lam"][0] - pa_[ka]["lam"][0], lb - la, 3), "bD_diff": qq(pb_[kb]["bD"][0] - pa_[ka]["bD"][0], Db[:, 1, yc_b] - Da[:, 1, yc_a])}
R["contrasts"] = {c: {"rejected_minus_accepted": contrast("oa_accepted", "oa_rejected", c), "far_below_minus_far_above": contrast("oa_far_above", "oa_far_below", c)} for c in ("none", "both")}
# paired comparison on the same rejected papers of 2021-2024: later acceptance against citations
for c in ("none", "both"):
    D = DRAWS[f"rejected_2021_2024|{c}|val"]; lam = D[:, 1, :] / D[:, 0, :]; pt = [R["rejected_2021_2024"][c]["y"][k]["lam"][0] for k in ("pub", "lc", "oa")]
    R["contrasts"][c]["same_rejected_later_minus_gs"] = qq(pt[0] - pt[1], lam[:, 0] - lam[:, 1], 3); R["contrasts"][c]["same_rejected_later_minus_oa"] = qq(pt[0] - pt[2], lam[:, 0] - lam[:, 2], 3)
R["shares"] = {"later": float(M5["pub"].mean()), "later45": float(M5.pub45.mean()), "later35": float(M5.pub35.mean()), "n_later": int(M5["pub"].sum()), "n_later45": int(M5.pub45.sum()), "n_later35": int(M5.pub35.sum())}
json.dump(R, open(C + "/paper_numbers_v14_final.json", "w"), indent=1); np.savez_compressed(C + "/boot_draws_v14.npz", **{k.replace("|", "__"): v for k, v in DRAWS.items()})
print("contrasts:", json.dumps(R["contrasts"])); print("saved (%.0f s)" % (time.time() - t0))
