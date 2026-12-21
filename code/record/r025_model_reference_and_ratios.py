# Record of the analysis, cell 25 of the notebook (2026-12-18 18:26 UTC+1).
# The model's internal reference (lambda*) and the ratios of the audit.
# Reads: audit_res2.pkl, audit_res4.pkl, audit_tab.pkl.  Writes: model_q1.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle
import numpy as np, pandas as pd
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
rng = np.random.default_rng(20261218)
TAB = pickle.load(open(os.path.join(C, "audit_tab.pkl"), "rb"))["TAB"]
ALL = pd.concat([df for df in TAB.values()]); ALL["d"] = ALL.m1 - ALL.m0
d2 = pickle.load(open(os.path.join(C, "audit_res2.pkl"), "rb")); P = d2["P"]
d4 = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb")); M, V = d4["M"], d4["V"]

def dm(x, g):                                   # demean within groups
    x = np.asarray(x, float)
    return x - pd.Series(x).groupby(np.asarray(g)).transform("mean").values

def moments(m0, d, y=None):
    V0 = float(np.mean(m0 * m0)); VD = float(np.mean(d * d)); S = float(-np.mean(m0 * d))
    out = dict(V0=V0, VD=VD, S=S, lam_star=S / VD, corr_m1_d=float(np.corrcoef(m0 + d, d)[0, 1]), corr_m0_d=float(np.corrcoef(m0, d)[0, 1]))
    if y is not None:
        cy0 = float(np.mean(y * m0)); cyd = float(np.mean(y * d)); c = cyd / cy0
        det = V0 * VD - S * S
        b0 = (cy0 * VD + S * cyd) / det; b1 = (S * cy0 + V0 * cyd) / det
        out.update(c=c, b0=b0, b1=b1, lam=b1 / b0, lam_from_c=(S + c * V0) / (VD + c * S), theta=b1 - b0,
                   corr_y_d=float(np.corrcoef(y, d)[0, 1]), corr_y_m0=float(np.corrcoef(y, m0)[0, 1]))
    return out

def boot(df, gcol, fn, B=1000):
    """stratified paper-level bootstrap; fn maps a dataframe to a dict of scalars"""
    idx_by = [np.flatnonzero((df[gcol] == g).values) for g in sorted(df[gcol].unique())]
    est = fn(df); keys = list(est)
    draws = np.empty((B, len(keys)))
    for b in range(B):
        ii = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])
        r = fn(df.iloc[ii]); draws[b] = [r[k] for k in keys]
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {k: (est[k], lo[j], hi[j]) for j, k in enumerate(keys)}

# ---------- 1. the internal benchmark lambda* = -Cov(M0, D)/Var(D), scores only ----------
print("1. BENCHMARK from scores alone (within cohort)")
rows = []
for y, df in ALL.groupby("year"):
    m0 = dm(df.m0, df.year); d = dm(df.d, df.year); mo = moments(m0, d)
    rows.append(dict(cohort=y, n=len(df), mean_d=df.d.mean(), sh_changed=(df.d != 0).mean(), sh_up=(df.d > 0).mean(), sh_down=(df.d < 0).mean(),
                     sd_m0=df.m0.std(), sd_d=df.d.std(), **{k: mo[k] for k in ("lam_star", "corr_m0_d", "corr_m1_d")}))
print(pd.DataFrame(rows).round(4).to_string(index=False))
f_star = lambda df: {"lam_star": moments(dm(df.m0, df.year), dm(df.d, df.year))["lam_star"]}
pops = {"all submissions 2021-2025": ALL, "all submissions 2021-2024": ALL[ALL.year <= 2024],
        "decided 2021-2024": ALL[(ALL.year <= 2024) & ALL.acc.notna()], "decided 2021-2025": ALL[ALL.acc.notna()],
        "not accepted 2021-2025 (reject+withdraw)": ALL[ALL.status.isin(["Reject", "Withdraw"])],
        "accepted 2021-2025": ALL[ALL.acc == 1], "rejected 2021-2024": ALL[(ALL.year <= 2024) & (ALL.acc == 0)]}
BENCH = {}
for name, df in pops.items():
    r = boot(df, "year", f_star, B=1000)["lam_star"]; BENCH[name] = (len(df),) + r
    print(f"   lambda* {name:42s} n={len(df):6d}  {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
# per cohort with CI
for y, df in ALL.groupby("year"):
    r = boot(df, "year", f_star, B=1000)["lam_star"]; BENCH[f"all {y}"] = (len(df),) + r
    print(f"   lambda* all submissions {y}: n={len(df)}  {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")

# ---------- 2. reproduce the audit ratios and add the content ratio ----------
print("\n2. CRITERIA")
Mp = M[M.year <= 2025].copy(); Mp["g"] = Mp.year
def f_pub(df, a="m0s", b="ds"):
    mo = moments(dm(df[a], df.g), dm(df[b], df.g), dm(df["pub"], df.g)); return {k: mo[k] for k in ("lam", "c", "lam_star", "theta", "b0", "b1", "lam_from_c", "corr_y_d", "corr_y_m0")}
r = boot(Mp, "year", f_pub, B=1000); print(" later publication, non-accepted 2021-2025, standardised scores, cohort FE; n =", len(Mp))
for k, v in r.items(): print(f"     {k:11s} {v[0]: .4f} [{v[1]: .4f}, {v[2]: .4f}]")
PUB = r
r2 = boot(Mp, "year", lambda df: f_pub(df, "m0", "d"), B=400); print("   (raw scores) lam %.4f [%.4f, %.4f]" % r2["lam"])
Vc = V.copy(); Vc["g"] = Vc.year.astype(str) + "|" + Vc.tier.astype(str)
def f_cit(df, a="m0", b="d", ycol="lc"):
    mo = moments(dm(df[a], df.g), dm(df[b], df.g), dm(df[ycol], df.g)); return {k: mo[k] for k in ("lam", "c", "lam_star", "theta", "b0", "b1", "lam_from_c", "corr_y_d", "corr_y_m0")}
r = boot(Vc, "g", f_cit, B=1000); print(" citations log(1+c), decided 2021-2024, cohort x decision-category FE; n =", len(Vc))
for k, v in r.items(): print(f"     {k:11s} {v[0]: .4f} [{v[1]: .4f}, {v[2]: .4f}]")
CIT = r
Vy = V.copy(); Vy["g"] = Vy.year
r3 = boot(Vy, "g", f_cit, B=400); print("   citations without conditioning on the decision: lam %.4f [%.4f, %.4f]; c %.4f" % (r3["lam"] + (r3["c"][0],)))

# ---------- 3. invariance on the same papers: rejected papers 2021-2024, two criteria ----------
print("\n3. SAME PAPERS, TWO CRITERIA (rejected after a decision, 2021-2024)")
J = M[(M.year <= 2024)].set_index("id")[["year", "pub", "status"]].join(P[["m0", "d", "lc", "acc"]], how="inner")
J = J[J.acc == 0].copy(); J["g"] = J.year
print("   n =", len(J), "| by cohort:", J.groupby("year").size().to_dict(), "| published later:", round(J["pub"].mean(), 4), "| status:", J.status.value_counts().to_dict())
def f_pair(df):
    m0 = dm(df.m0, df.g); d = dm(df.d, df.g)
    a = moments(m0, d, dm(df["pub"], df.g)); b = moments(m0, d, dm(df.lc, df.g))
    return {"lam_pub": a["lam"], "lam_cit": b["lam"], "diff": a["lam"] - b["lam"], "c_pub": a["c"], "c_cit": b["c"], "lam_star_sample": a["lam_star"],
            "theta_pub": a["theta"], "theta_cit": b["theta"], "b0_pub": a["b0"], "b0_cit": b["b0"]}
PAIR = boot(J, "year", f_pair, B=2000)
for k, v in PAIR.items(): print(f"     {k:16s} {v[0]: .4f} [{v[1]: .4f}, {v[2]: .4f}]")
# same thing with a standardised citation rank and the top-10% indicator as criteria
Jr = J.join(P[["pct", "top10"]]);
for yc in ("pct", "top10"):
    rr = boot(Jr, "year", lambda df: {"lam": moments(dm(df.m0, df.g), dm(df.d, df.g), dm(df[yc], df.g))["lam"]}, B=500)["lam"]
    print(f"   criterion {yc:6s}: lam {rr[0]:.3f} [{rr[1]:.3f}, {rr[2]:.3f}]")
pickle.dump(dict(BENCH=BENCH, PUB=PUB, CIT=CIT, PAIR=PAIR, nJ=len(J)), open(os.path.join(C, "model_q1.pkl"), "wb"))
