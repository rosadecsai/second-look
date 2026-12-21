"""The main estimates again, stored with six decimals and computed from the same bootstrap
draws (output/boot_draws_v14.npz of script 10), so that the text and the tables round the
same stored value.

Writes output/paper_numbers_v14_final.json.

This is the analysis code as it was run on 20 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import os, json, pickle, time
import numpy as np, pandas as pd, scipy.sparse as sp
C = OUT; t0 = time.time()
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
M5["pub45"] = (((M5.cos >= 0.45) & (M5.shared > 0)) | (M5.exact & (M5.exact_shared > 0))).astype(float)
M5["pub35"] = (((M5.cos >= 0.35) & (M5.shared > 0)) | (M5.exact & (M5.exact_shared > 0))).astype(float)
M5 = M5.join(K[CT + ["topic"]], on=["year", "id"])
cols = ["year", "id", "status", "m0", "d", "oa"]
CIT = pd.concat([j[cols + ["lc"]], t5[cols]], ignore_index=True); CIT["acc"] = (CIT.status != "Reject").astype(int); CIT["bin"] = np.round((CIT.m0 + CIT.d) / 0.25).astype(int)
CIT = CIT.join(CIT.groupby(["year", "bin"]).acc.mean().rename("rate"), on=["year", "bin"]).join(K[CT + ["topic"]], on=["year", "id"]).join(M5.set_index(["year", "id"])[["pub"]], on=["year", "id"])
def codes(*arrs): return pd.factorize(pd.MultiIndex.from_arrays(arrs))[0]
def make(df, ycols, ctrl, eq):
    n = len(df); year = df.year.values
    g1 = codes(year, df.status.values, np.round((df.m0.values + df.d.values) / 0.25).astype(int)) if eq else codes(year, df.status.values)
    groups = [g1]; X = [df.d.values] if eq else [df.m0.values, df.d.values]
    if ctrl: groups.append(codes(year, df.topic.values)); X += [df[c].values for c in CT]
    Z = np.column_stack([df[c].values for c in ycols] + X).astype(float)
    return Z, groups, [sp.csr_matrix((np.ones(n), (g, np.arange(n))), shape=(g.max() + 1, n)) for g in groups]
def solve(Z, w, groups, Ps, q):
    Z = Z.copy()
    for it in range(400):
        mx = 0.0
        for g, P in zip(groups, Ps):
            ws = P @ w; s = P @ (Z * w[:, None]); ok = ws > 0; mu = np.zeros_like(s); mu[ok] = s[ok] / ws[ok][:, None]
            Z -= mu[g]; mx = max(mx, float(np.abs(mu).max()))
        if len(groups) == 1 or mx < 1e-9: break
    Xw = Z[:, q:] * w[:, None]
    return np.linalg.lstsq(Xw.T @ Z[:, q:], Xw.T @ Z[:, :q], rcond=None)[0]
DR = np.load(C + "/boot_draws_v14.npz"); OLD = json.load(open(C + "/paper_numbers_v14_final.json"))
qq = lambda pt, v: [round(float(pt), 6)] + [round(float(x), 6) for x in np.percentile(v.astype(np.float64), [2.5, 97.5])]
rej = M5[M5.status == "Reject"]; A_ = CIT[CIT.acc == 1]; R_ = CIT[CIT.acc == 0]
S = [("later_not_accepted", M5, ["pub", "pub45", "pub35"]), ("later_rejected", rej, ["pub"]), ("later_far_below", rej[isfar(rej)], ["pub"]),
     ("oa_accepted", A_, ["oa"]), ("oa_rejected", R_, ["oa"]), ("oa_far_above", A_[A_.rate >= 0.95], ["oa"]), ("oa_far_below", R_[R_.rate < 0.05], ["oa"]),
     ("oa_all", CIT, ["oa"]), ("all_2021_2024", CIT[CIT.year <= 2024], ["lc", "oa"]), ("oa_all_2025", CIT[CIT.year == 2025], ["oa"]),
     ("accepted_2021_2024", A_[A_.year <= 2024], ["lc", "oa"]), ("rejected_2021_2024", R_[R_.year <= 2024], ["pub", "lc", "oa"]), ("gs_far_below", R_[(R_.rate < 0.05) & (R_.year <= 2024)], ["lc"]),
     ("gs_far_above", A_[(A_.rate >= 0.95) & (A_.year <= 2024)], ["lc"])]
jobs = [(n, d, y, c) for c in (False, True) for (n, d, y) in S]
for y in (2021, 2022, 2023, 2024, 2025):
    jobs += [(f"later_not_accepted_{y}", M5[M5.year == y], ["pub"], False), (f"oa_all_{y}", CIT[CIT.year == y], ["oa"], False), (f"oa_accepted_{y}", A_[A_.year == y], ["oa"], False), (f"oa_rejected_{y}", R_[R_.year == y], ["oa"], False)]
R = {}; PT = {}; worst = 0.0
for name, df, ycols, ctrl in jobs:
    df = df.dropna(subset=ycols).reset_index(drop=True); n = len(df); q = len(ycols); cn = "both" if ctrl else "none"; res = {"n": n, "y": {}}
    assert n == OLD[name][cn]["n"]
    for eq in (False, True):
        Z, groups, Ps = make(df, ycols, ctrl, eq); b = solve(Z, np.ones(n), groups, Ps, q); D = DR[f"{name}__{cn}__{'eq' if eq else 'val'}"]; PT[(name, cn, eq)] = b
        for c, yc in enumerate(ycols):
            e = res["y"].setdefault(yc, {}); o = OLD[name][cn]["y"][yc]
            if eq: e["eq"] = qq(b[0, c], D[:, 0, c]); worst = max(worst, abs(e["eq"][0] - o["eq"][0]))
            else:
                e["b0"] = qq(b[0, c], D[:, 0, c]); e["bD"] = qq(b[1, c], D[:, 1, c]); e["lam"] = qq(b[1, c] / b[0, c], D[:, 1, c] / D[:, 0, c]); e["theta"] = qq(b[1, c] - b[0, c], D[:, 1, c] - D[:, 0, c])
                worst = max(worst, abs(e["lam"][0] - o["lam"][0]), abs(e["b0"][0] - o["b0"][0]))
    R.setdefault(name, {})[cn] = res
print("largest difference from the rounded file (point estimates): %.6f" % worst)
def contrast(a, b, c):
    Da, Db = DR[f"{a}__{c}__val"].astype(float), DR[f"{b}__{c}__val"].astype(float); la, lb = Da[:, 1, 0] / Da[:, 0, 0], Db[:, 1, 0] / Db[:, 0, 0]
    ea, eb = R[a][c]["y"]["oa"], R[b][c]["y"]["oa"]
    return {"lam_diff": qq(eb["lam"][0] - ea["lam"][0], lb - la), "bD_diff": qq(eb["bD"][0] - ea["bD"][0], Db[:, 1, 0] - Da[:, 1, 0])}
R["contrasts"] = {c: {"rejected_minus_accepted": contrast("oa_accepted", "oa_rejected", c), "far_below_minus_far_above": contrast("oa_far_above", "oa_far_below", c)} for c in ("none", "both")}
for c in ("none", "both"):
    D = DR[f"rejected_2021_2024__{c}__val"].astype(float); lam = D[:, 1, :] / D[:, 0, :]; pt = [R["rejected_2021_2024"][c]["y"][k]["lam"][0] for k in ("pub", "lc", "oa")]
    R["contrasts"][c]["same_rejected_later_minus_gs"] = qq(pt[0] - pt[1], lam[:, 0] - lam[:, 1]); R["contrasts"][c]["same_rejected_later_minus_oa"] = qq(pt[0] - pt[2], lam[:, 0] - lam[:, 2])
R["shares"] = {"later": float(M5["pub"].mean()), "later45": float(M5.pub45.mean()), "later35": float(M5.pub35.mean()), "n_later": int(M5["pub"].sum()), "n_later45": int(M5.pub45.sum()), "n_later35": int(M5.pub35.sum())}
R["meta"] = {"bootstrap_replications": 1000, "strata": "edition", "interval": "percentile 95%", "controls": "topic x edition (40 clusters), log authors, log(1+record), top-20 institution, US, China, professor, institution recorded"}
json.dump(R, open(C + "/paper_numbers_v14_final.json", "w"), indent=1)
for k in ("later_not_accepted", "oa_accepted", "oa_rejected", "rejected_2021_2024"):
    for c in ("none", "both"): print(k, c, {yc: (v["lam"], v["eq"]) for yc, v in R[k][c]["y"].items()})
print("contrasts", json.dumps(R["contrasts"])); print("shares", R["shares"]); print("done %.0f s" % (time.time() - t0))
