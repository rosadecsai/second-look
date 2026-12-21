# Record of the analysis, cell 73 of the notebook (2026-12-19 10:10 UTC+1).
# Weight of the ICLR 2026 chairs measured like later acceptance; resubmission check.
# Reads: iclr_panels.pkl, audit_res4.pkl, audit_match.pkl, model_q*.pkl.  Writes: paper_numbers_v11_c.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, json
import numpy as np, pandas as pd
C = os.path.join(os.environ["CS_WORKDIR"], ".cache")
S_ = pickle.load(open(os.path.join(C, "iclr_panels.pkl"), "rb"))["S"]; M = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb"))["M"]; Cm = pickle.load(open(os.path.join(C, "audit_match.pkl"), "rb"))["C"]
q2 = pickle.load(open(os.path.join(C, "model_q2.pkl"), "rb")); q3 = pickle.load(open(os.path.join(C, "model_q3.pkl"), "rb"))
acc_set = {"Poster", "Oral", "Spotlight", "Top-5%", "Top-25%"}; rows = []
for pid, pf in S_["2026_fin"].items():
    a, b = S_["2026_1112"].get(pid), S_["2026_1126"].get(pid)
    if a is None or b is None: continue
    common = [r for r in a["revs"] if r in b["revs"] and not (np.isnan(a["revs"][r][0]) or np.isnan(b["revs"][r][0]))]
    if len(common) < 3: continue
    r0 = np.array([a["revs"][r][0] for r in common]); r1 = np.array([b["revs"][r][0] for r in common]); rows.append((pid, pf["status"], r0.mean(), (r1 - r0).mean(), len(common)))
D26 = pd.DataFrame(rows, columns=["id", "status", "m0", "d", "k"]); dec = D26[D26.status.isin(acc_set | {"Reject"})].copy(); dec["acc"] = dec.status.isin(acc_set).astype(float)
print("2026 statuses:", D26.status.value_counts().to_dict()); print("decided:", len(dec), "| accepted:", int(dec.acc.sum()), "| erased raise:", int((dec.d > 0).sum()), "| erased change of any sign:", int((dec.d != 0).sum()))
def logit(X, y, it=60):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b)); step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1]), X.T @ (y - p)); b += step
        if np.max(np.abs(step)) < 1e-9: break
    return b
def both(df):
    X = np.c_[np.ones(len(df)), df.m0.values, df.d.values]; bl = logit(X, df.acc.values); bo = np.linalg.lstsq(X, df.acc.values, rcond=None)[0]; return bl[2] / bl[1], bo[2] / bo[1], bo[1], bo[2]
rng = np.random.default_rng(2026); e = both(dec); bs = np.array([both(dec.iloc[rng.integers(0, len(dec), len(dec))]) for _ in range(1000)]); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
R = {"chairs_2026": {"n": len(dec), "logit_ratio": [round(float(e[0]), 3), round(float(lo[0]), 3), round(float(hi[0]), 3)], "linear_ratio": [round(float(e[1]), 3), round(float(lo[1]), 3), round(float(hi[1]), 3)], "linear_b0": [round(float(e[2]), 4), round(float(lo[2]), 4), round(float(hi[2]), 4)], "linear_bD": [round(float(e[3]), 4), round(float(lo[3]), 4), round(float(hi[3]), 4)]}}
print("chairs 2026:", R["chairs_2026"]); print("later acceptance 2021-2025: linear ratio", [round(float(x), 3) for x in q3["lam_lin_raw"]], "| logit ratio", [round(float(x), 3) for x in q3["lam_logit"]])
# middle of the score range only, where the linear probability model is least strained
mid = dec[(dec.m0 >= 4.0) & (dec.m0 <= 6.5)]; em = both(mid); print("chairs, first-look score between 4 and 6.5: n", len(mid), "| logit ratio", round(float(em[0]), 3), "| linear ratio", round(float(em[1]), 3))
# ---- fresh panel: which editions, and with the 2026 -> 2027 pairs
print("\nfresh panel, pairs with similarity >= 0.55 by edition of origin:", Cm[Cm.cos >= 0.55].year.value_counts().sort_index().to_dict())
for k in ("fresh_cos>=0.55", "fresh_cos>=0.70"): print(k, "n", q2[k][0], {kk: [round(float(x), 3) for x in vv] for kk, vv in q2[k][1].items() if kk in ("lam", "theta", "b0", "b1")})
sd0 = pickle.load(open(os.path.join(C, "audit_match.pkl"), "rb"))["sd0"]
def fresh(df, reps=1000, seed=9):
    df = df.reset_index(drop=True)
    def one(s):
        g = pd.factorize(s.year.astype(str) + s.status)[0]; ng = g.max() + 1; cnt = np.bincount(g, minlength=ng); dmn = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
        X = np.c_[dmn(s.m0.values / s.year.map(sd0).values), dmn(s.d.values / s.year.map(sd0).values)]; b = np.linalg.lstsq(X, dmn(s.z.values), rcond=None)[0]; return b[1] / b[0], b[0], b[1]
    rng = np.random.default_rng(seed); bs = np.array([one(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(reps)]); pt = one(df)
    return {"n": len(df), "lam": [round(float(pt[0]), 3)] + [round(float(x), 3) for x in np.percentile(bs[:, 0], [2.5, 97.5])], "b0": [round(float(pt[1]), 3)] + [round(float(x), 3) for x in np.percentile(bs[:, 1], [2.5, 97.5])], "bD": [round(float(pt[2]), 3)] + [round(float(x), 3) for x in np.percentile(bs[:, 2], [2.5, 97.5])]}
F = Cm[Cm.cos >= 0.55].dropna(subset=["z"]); R["fresh_2021_2025"] = fresh(F[F.year <= 2025]); R["fresh_2026"] = fresh(F[F.year == 2026]); R["fresh_all"] = fresh(F); R["fresh_by_year_n"] = {int(k): int(v) for k, v in F.year.value_counts().sort_index().items()}
print("fresh panel 2021-2025:", R["fresh_2021_2025"]); print("fresh panel, erased raises of 2026 against the 2027 first look:", R["fresh_2026"]); print("all together:", R["fresh_all"])
# ---- does a raise predict resubmission to the next ICLR at equal final score?
res = set(zip(Cm[Cm.cos >= 0.55].year, Cm[Cm.cos >= 0.55].id)); Mx = M.copy(); Mx["resub"] = [float((y, i) in res) for y, i in zip(Mx.year, Mx.id)]; Mx["m1x"] = Mx.m0 + Mx.d
print("\nnot accepted papers:", len(Mx), "| resubmitted to the next ICLR (matched):", int(Mx.resub.sum()), f"({100 * Mx.resub.mean():.2f}%)", "| by edition %:", (100 * Mx.groupby("year").resub.mean()).round(2).to_dict())
def binned_t(df, ycol, reps=1000, seed=5):
    df = df.reset_index(drop=True); g0 = pd.factorize(df.year.astype(str) + df.status + "_" + np.round(df.m1x / 0.25).astype(int).astype(str))[0]; y, d = df[ycol].values.astype(float), df.d.values.astype(float)
    def one(ii):
        gg = pd.factorize(g0[ii])[0]; ng = gg.max() + 1; cnt = np.bincount(gg, minlength=ng); dmn = lambda x: x - (np.bincount(gg, weights=x, minlength=ng) / cnt)[gg]; Y, D = dmn(y[ii]), dmn(d[ii]); return (D @ Y) / (D @ D)
    rng = np.random.default_rng(seed); yrs = df.year.values; idx_by = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; bs = [one(np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])) for _ in range(reps)]
    return [round(float(one(np.arange(len(df)))), 5)] + [round(float(x), 5) for x in np.percentile(bs, [2.5, 97.5])] + [len(df)]
def lin_t(df, ycol, reps=1000, seed=6):
    df = df.reset_index(drop=True); g0 = pd.factorize(df.year.astype(str) + df.status)[0]; y, m0, d = df[ycol].values.astype(float), df.m0.values.astype(float), df.d.values.astype(float)
    def one(ii):
        gg = pd.factorize(g0[ii])[0]; ng = gg.max() + 1; cnt = np.bincount(gg, minlength=ng); dmn = lambda x: x - (np.bincount(gg, weights=x, minlength=ng) / cnt)[gg]; b = np.linalg.lstsq(np.c_[dmn(m0[ii]), dmn(d[ii])], dmn(y[ii]), rcond=None)[0]; return b[0], b[1]
    rng = np.random.default_rng(seed); yrs = df.year.values; idx_by = [np.flatnonzero(yrs == v) for v in np.unique(yrs)]; bs = np.array([one(np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])) for _ in range(reps)]); pt = one(np.arange(len(df)))
    return {"b0": [round(float(pt[0]), 5)] + [round(float(x), 5) for x in np.percentile(bs[:, 0], [2.5, 97.5])], "bD": [round(float(pt[1]), 5)] + [round(float(x), 5) for x in np.percentile(bs[:, 1], [2.5, 97.5])]}
R["resub"] = {"n": len(Mx), "share": round(float(100 * Mx.resub.mean()), 2), "equal_final_all": binned_t(Mx, "resub"), "equal_final_rejected": binned_t(Mx[Mx.status == "Reject"], "resub"), "linear_all": lin_t(Mx, "resub"), "linear_rejected": lin_t(Mx[Mx.status == "Reject"], "resub"), "share_rejected": round(float(100 * Mx[Mx.status == "Reject"].resub.mean()), 2)}
print("resubmission to the next ICLR, effect of one revised point at equal final score (probability):", R["resub"]["equal_final_all"], "| rejected only:", R["resub"]["equal_final_rejected"]); print("linear, first-look point and revised point:", R["resub"]["linear_all"], "| rejected:", R["resub"]["linear_rejected"])
json.dump(R, open(os.path.join(C, "paper_numbers_v11_c.json"), "w"), indent=1)
