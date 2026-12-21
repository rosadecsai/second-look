# Record of the analysis, cell 27 of the notebook (2026-12-18 18:32 UTC+1).
# Stakes in the decisions, transfer ratio, new-panel yardstick and the reviewer table.
# Reads: audit_*.pkl, iclr_panels.pkl.  Writes: model_q2.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle
import numpy as np, pandas as pd
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
rng = np.random.default_rng(20261218)
TAB = pickle.load(open(os.path.join(C, "audit_tab.pkl"), "rb"))["TAB"]
ALL = pd.concat([df for df in TAB.values()]); ALL["d"] = ALL.m1 - ALL.m0
d2 = pickle.load(open(os.path.join(C, "audit_res2.pkl"), "rb")); P = d2["P"]
d4 = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb")); M, V = d4["M"], d4["V"]
def dm(x, g):
    x = np.asarray(x, float); return x - pd.Series(x).groupby(np.asarray(g)).transform("mean").values
OUT = {}

# ---------- (a) what is at stake: decisions that depend on how a revised point is counted ----------
print("(a) STAKES: share of the accepted set that changes when a revised point counts w instead of 1")
dec = ALL[ALL.acc.notna()].copy()
rows = []
for y, df in dec.groupby("year"):
    k = int(df.acc.sum()); n = len(df); res = {"cohort": y, "decided": n, "accepted": k, "changed_score": round((df.d != 0).mean(), 4)}
    for w in (0.5, 0.72, 0.0):
        sh = []
        for rep in range(200):
            tb = rng.random(n) * 1e-6                       # random tie-break, the same for both rankings
            top1 = set(np.argsort(-(df.m1.values + tb))[:k]); topw = set(np.argsort(-(df.m0.values + w * df.d.values + tb))[:k])
            sh.append(1 - len(top1 & topw) / k)
        res[f"w={w}"] = round(float(np.mean(sh)), 4)
    # how well each index reproduces the actual decisions
    for name, idx in (("final", df.m1.values), ("w=0.5", df.m0.values + 0.5 * df.d.values), ("initial", df.m0.values)):
        tb = rng.random(n) * 1e-6; top = np.zeros(n, bool); top[np.argsort(-(idx + tb))[:k]] = True
        res["agree_" + name] = round(float((top == (df.acc.values == 1)).mean()), 4)
    rows.append(res)
ST = pd.DataFrame(rows); print(ST.to_string(index=False)); OUT["stakes"] = ST
tot = ST.accepted.sum(); print("   pooled share of accepted set that changes: w=0.5 -> %.4f ; w=0.72 -> %.4f ; w=0 -> %.4f" % tuple((ST[c] * ST.accepted).sum() / tot for c in ("w=0.5", "w=0.72", "w=0.0")))
OUT["stakes_pooled"] = {c: float((ST[c] * ST.accepted).sum() / tot) for c in ("w=0.5", "w=0.72", "w=0.0")}

# ---------- (b) transfer ratio backed out from lambda (same papers: rejected 2021-2024) ----------
print("\n(b) TRANSFER RATIO, rejected 2021-2024, same papers")
J = M[(M.year <= 2024)].set_index("id")[["year", "pub"]].join(P[["m0", "d", "lc", "acc"]], how="inner"); J = J[J.acc == 0].copy()
def stats(df):
    m0 = dm(df.m0, df.year); d = dm(df.d, df.year); V0 = np.mean(m0 * m0); VD = np.mean(d * d); S = -np.mean(m0 * d)
    o = {"V0": V0, "VD": VD, "S": S, "cov_m1_m0": V0 - S, "cov_m1_d": VD - S}
    for nm, col in (("pub", "pub"), ("cit", "lc")):
        yv = dm(df[col], df.year); c = np.mean(yv * d) / np.mean(yv * m0); lam = (S + c * V0) / (VD + c * S)
        ca = (VD - S) / (V0 - S); o["lam_" + nm] = lam; o["c_" + nm] = c; o["t_" + nm] = c / ca
        r2_full = 1 - np.sum((yv - np.c_[m0, d] @ np.linalg.lstsq(np.c_[m0, d], yv, rcond=None)[0]) ** 2) / np.sum(yv ** 2)
        m1 = m0 + d; r2_m1 = (np.mean(yv * m1) ** 2) / (np.mean(m1 * m1) * np.mean(yv * yv))
        r2_m0 = (np.mean(yv * m0) ** 2) / (V0 * np.mean(yv * yv))
        o["R2_full_" + nm] = r2_full; o["R2_final_" + nm] = r2_m1; o["R2_initial_" + nm] = r2_m0
        # loss identity: SS lost by using the final score = b0^2 (lam-1)^2 * SS of D residualised on M1
        b = np.linalg.lstsq(np.c_[m0, d], yv, rcond=None)[0]; dres = d - m1 * (np.mean(d * m1) / np.mean(m1 * m1))
        o["loss_formula_" + nm] = (b[0] ** 2) * (lam - 1) ** 2 * np.sum(dres ** 2) / np.sum(yv ** 2); o["loss_direct_" + nm] = r2_full - r2_m1
    o["c_aligned"] = (VD - S) / (V0 - S)
    return o
est = stats(J); keys = list(est); B = 1000; draws = np.empty((B, len(keys)))
ix_by = [np.flatnonzero((J.year == y).values) for y in sorted(J.year.unique())]
for b in range(B):
    ii = np.concatenate([rng.choice(ix, len(ix)) for ix in ix_by]); r = stats(J.iloc[ii]); draws[b] = [r[k] for k in keys]
lo, hi = np.percentile(draws, [2.5, 97.5], axis=0); OUT["transfer"] = {k: (est[k], lo[j], hi[j]) for j, k in enumerate(keys)}
for j, k in enumerate(keys): print(f"   {k:18s} {est[k]: .5f} [{lo[j]: .5f}, {hi[j]: .5f}]")
print("   n =", len(J))

# ---------- (c) fresh panel at next year's ICLR ----------
print("\n(c) FRESH PANEL NEXT YEAR")
Cm = pickle.load(open(os.path.join(C, "audit_match.pkl"), "rb"))["C"]
for thr, lab in ((0.55, "cos>=0.55"), (0.70, "cos>=0.70")):
    Q = Cm[Cm.cos >= thr].copy()
    def f(df):
        m0 = dm(df.m0, df.year); d = dm(df.d, df.year); z = dm(df.z, df.year); V0 = np.mean(m0 * m0); VD = np.mean(d * d); S = -np.mean(m0 * d)
        c = np.mean(z * d) / np.mean(z * m0); det = V0 * VD - S * S; b0 = (np.mean(z * m0) * VD + S * np.mean(z * d)) / det; b1 = (S * np.mean(z * m0) + V0 * np.mean(z * d)) / det
        return {"lam": b1 / b0, "theta": b1 - b0, "b0": b0}
    e = f(Q); ks = list(e); dr = np.empty((2000, len(ks))); ixb = [np.flatnonzero((Q.year == y).values) for y in sorted(Q.year.unique())]
    for b in range(2000):
        ii = np.concatenate([rng.choice(ix, len(ix)) for ix in ixb]); r = f(Q.iloc[ii]); dr[b] = [r[k] for k in ks]
    l, h = np.percentile(dr, [2.5, 97.5], axis=0)
    print(f"   {lab}: n={len(Q)} by year {Q.groupby('year').size().to_dict()} | " + " | ".join(f"{k} {e[k]:.3f} [{l[j]:.3f}, {h[j]:.3f}]" for j, k in enumerate(ks)))
    OUT["fresh_" + lab] = (len(Q), {k: (e[k], l[j], h[j]) for j, k in enumerate(ks)})

# ---------- (d) reviewer level: what moves when the verdict moves ----------
print("\n(d) REVIEWER LEVEL")
pan = pickle.load(open(os.path.join(C, "iclr_panels.pkl"), "rb")); S_ = pan["S"]
def pair(a, b, active_only=False):
    rows = []
    for pid, pa in S_[a].items():
        pb = S_[b].get(pid)
        if pb is None: continue
        if active_only and not (pa["status"] == "Active" and pb["status"] == "Active"): continue
        for rid, (r0, c0) in pa["revs"].items():
            if rid in pb["revs"]:
                r1, c1 = pb["revs"][rid]; rows.append((pid, rid, r0, c0, r1, c1))
    return pd.DataFrame(rows, columns=["id", "rid", "rating0", "confidence0", "rating1", "confidence1"]).dropna()
REV = pickle.load(open(os.path.join(C, "rev_long.pkl"), "rb"))
sets = {"ICLR 2024": REV[2024], "ICLR 2025": REV[2025], "ICLR 2026 (12 to 26 Nov 2025)": pair("2026_1112", "2026_1126"),
        "ICLR 2027 (all)": pair("2027_ini", "2027_fin"), "ICLR 2027 (active papers)": pair("2027_ini", "2027_fin", True)}
print("   statuses 2027 fin:", pd.Series([v["status"] for v in S_["2027_fin"].values()]).value_counts().to_dict())
rowsR = []
for name, df in sets.items():
    ok = df.dropna(subset=["rating0", "rating1", "confidence0", "confidence1"]); ch = ok[ok.rating1 != ok.rating0]; st = ok[ok.rating1 == ok.rating0]
    cc = ch[ch.confidence1 != ch.confidence0]
    # within-paper slope of 'changed' on initial confidence, cluster-robust by paper
    x = dm(ok.confidence0, ok.id); yv = dm((ok.rating1 != ok.rating0).astype(float), ok.id); sxx = np.sum(x * x); beta = np.sum(x * yv) / sxx
    u = yv - beta * x; se = np.sqrt(np.sum(pd.Series(x * u).groupby(ok.id.values).sum().values ** 2)) / sxx
    rowsR.append({"cohort": name, "reviews": len(ok), "papers": ok.id.nunique(), "rating_changed": (ok.rating1 != ok.rating0).mean(), "up": (ok.rating1 > ok.rating0).mean(),
                  "conf_changed": (ok.confidence1 != ok.confidence0).mean(), "changers": len(ch), "conf_same_among_changers": (ch.confidence1 == ch.confidence0).mean(),
                  "conf_up_among_changers": (ch.confidence1 > ch.confidence0).mean(), "conf_down_among_changers": (ch.confidence1 < ch.confidence0).mean(),
                  "share_up_given_conf_moved": (cc.confidence1 > cc.confidence0).mean(), "n_conf_moved": len(cc), "conf_changed_among_nonchangers": (st.confidence1 != st.confidence0).mean(),
                  "slope_within_paper": beta, "se": se})
    print("  ", name, "P(change | conf0):", {int(k): round(v, 4) for k, v in ok.groupby("confidence0").apply(lambda g: (g.rating1 != g.rating0).mean()).items()}, "n:", {int(k): int(v) for k, v in ok.groupby("confidence0").size().items()})
RT = pd.DataFrame(rowsR); print(RT.round(4).T.to_string()); OUT["reviewer"] = RT
sub = []
for y, fields in ((2024, ["correctness", "technical_novelty"]), (2025, ["soundness", "contribution", "presentation"])):
    ok = REV[y]; up = ok[ok.rating1 > ok.rating0]
    for fld in ["confidence"] + fields:
        sub.append({"cohort": y, "field": fld, "raisers": len(up), "unchanged_among_raisers": (up[fld + "1"] == up[fld + "0"]).mean(), "up": (up[fld + "1"] > up[fld + "0"]).mean(), "down": (up[fld + "1"] < up[fld + "0"]).mean()})
    anyf = np.zeros(len(up), bool)
    for fld in ["confidence"] + fields: anyf |= (up[fld + "1"] != up[fld + "0"]).values
    sub.append({"cohort": y, "field": "ANY other field", "raisers": len(up), "unchanged_among_raisers": 1 - anyf.mean(), "up": np.nan, "down": np.nan})
SB = pd.DataFrame(sub); print(SB.round(4).to_string(index=False)); OUT["subscores"] = SB
pickle.dump(OUT, open(os.path.join(C, "model_q2.pkl"), "wb"))
