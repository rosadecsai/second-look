# Record of the analysis, cell 34 of the notebook (2026-12-18 18:38 UTC+1).
# All numbers of the first draft; ICLR 2026 and the new panel recomputed.
# Reads: model_q*.pkl, fig_rows.pkl, audit_*.pkl, iclr_panels.pkl.  Writes: paper_numbers.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, json
import numpy as np, pandas as pd
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
rng = np.random.default_rng(1812)
def dm(x, g):
    x = np.asarray(x, float); return x - pd.Series(x).groupby(np.asarray(g)).transform("mean").values
def logit(X, y, it=60):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b)); grad = X.T @ (y - p); H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1]); step = np.linalg.solve(H, grad); b += step
        if np.max(np.abs(step)) < 1e-9: break
    return b
NUM = {}
q1 = pickle.load(open(os.path.join(C, "model_q1.pkl"), "rb")); q2 = pickle.load(open(os.path.join(C, "model_q2.pkl"), "rb")); q3 = pickle.load(open(os.path.join(C, "model_q3.pkl"), "rb"))
fr = pickle.load(open(os.path.join(C, "fig_rows.pkl"), "rb"))
tri = lambda t: [float(t[0]), float(t[1]), float(t[2])]
NUM["bench_all_2021_2025"] = {"n": int(q1["BENCH"]["all submissions 2021-2025"][0]), "est": tri(q1["BENCH"]["all submissions 2021-2025"][1:])}
for y in range(2021, 2026): NUM[f"bench_{y}"] = {"n": int(q1["BENCH"][f"all {y}"][0]), "est": tri(q1["BENCH"][f"all {y}"][1:])}
NUM["pub_all"] = {"n": 19878, "lam": tri(q3["lam_lin_raw"]), "theta_lin": tri(q3["theta_lin_raw"]), "b0": tri(q3["b0_lin_raw"]), "lam_logit": tri(q3["lam_logit"]),
                  "theta_same_final_bins": tri(q3["theta_bins_final"]), "mirror_same_initial_bins": tri(q3["kappa_bins_initial"])}
NUM["cit_all"] = {"n": 14168, **{k: tri(v) for k, v in q1["CIT"].items() if k in ("lam", "theta", "b0", "b1", "c", "corr_y_d", "corr_y_m0")}}
NUM["pair"] = {"n": int(q1["nJ"]), **{k: tri(v) for k, v in q1["PAIR"].items()}}
NUM["transfer"] = {k: tri(v) for k, v in q2["transfer"].items()}
NUM["stakes"] = {"by_cohort": q2["stakes"].to_dict("records"), "pooled": q2["stakes_pooled"], "accepted_total": int(q2["stakes"].accepted.sum()), "decided_total": int(q2["stakes"].decided.sum())}
NUM["reviewer"] = q2["reviewer"].to_dict("records"); NUM["subscores"] = q2["subscores"].to_dict("records")
NUM["chairs_2026_recorded"] = {"n": int(fr.n[2]), "lam": [float(fr.lam[2]), float(fr.lo[2]), float(fr.hi[2])]}

# ---- fresh panel a year later (cohorts 2021-2025) ----
Cm = pickle.load(open(os.path.join(C, "audit_match.pkl"), "rb"))["C"]; Q = Cm[(Cm.cos >= 0.55) & (Cm.year <= 2025)].copy()
def f(df):
    m0 = dm(df.m0, df.year); d = dm(df.d, df.year); z = dm(df.z, df.year); bb = np.linalg.lstsq(np.c_[m0, d], z, rcond=None)[0]; return bb[1] / bb[0], bb[1] - bb[0], bb[0], bb[1]
e = f(Q); ixb = [np.flatnonzero((Q.year == y).values) for y in sorted(Q.year.unique())]; dr = np.array([f(Q.iloc[np.concatenate([rng.choice(ix, len(ix)) for ix in ixb])]) for _ in range(4000)]); l, h = np.percentile(dr, [2.5, 97.5], axis=0)
NUM["fresh"] = {"n": len(Q), "lam": [e[0], l[0], h[0]], "theta": [e[1], l[1], h[1]], "b0": [e[2], l[2], h[2]], "b1": [e[3], l[3], h[3]], "shared_author_share_note": "validated earlier"}
print("fresh panel:", {k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in NUM["fresh"].items()})

# ---- ICLR 2026: erased changes; chairs' revealed weight; later publication ----
S_ = pickle.load(open(os.path.join(C, "iclr_panels.pkl"), "rb"))["S"]
acc_set = {"Poster", "Oral", "Spotlight", "Top-5%", "Top-25%"}
rows = []
for pid, pf in S_["2026_fin"].items():
    a, b = S_["2026_1112"].get(pid), S_["2026_1126"].get(pid)
    if a is None or b is None: continue
    common = [r for r in a["revs"] if r in b["revs"] and not (np.isnan(a["revs"][r][0]) or np.isnan(b["revs"][r][0]))]
    if len(common) < 3: continue
    r0 = np.array([a["revs"][r][0] for r in common]); r1 = np.array([b["revs"][r][0] for r in common])
    rows.append((pid, pf["status"], r0.mean(), (r1 - r0).mean(), len(common), float(np.mean([v[0] for v in pf["revs"].values()])) if pf["revs"] else np.nan))
D26 = pd.DataFrame(rows, columns=["id", "status", "m0", "d", "k", "m_fin"])
print("2026 statuses:", D26.status.value_counts().to_dict())
dec = D26[D26.status.isin(acc_set | {"Reject"})].copy(); dec["acc"] = dec.status.isin(acc_set).astype(float)
print("2026 decided with >=3 matched reviewers:", len(dec), "| accepted:", int(dec.acc.sum()), "| with erased raise:", int((dec.d > 0).sum()), "| with erased change:", int((dec.d != 0).sum()),
      "| mean |m_fin - m0| (official final vs 12-Nov):", round(float((dec.m_fin - dec.m0).abs().mean()), 4))
def f26(df):
    bb = logit(np.c_[np.ones(len(df)), df.m0.values, df.d.values], df.acc.values); return bb[2] / bb[1], bb[1], bb[2]
e = f26(dec); dr = np.array([f26(dec.iloc[rng.integers(0, len(dec), len(dec))]) for _ in range(1000)]); l, h = np.percentile(dr, [2.5, 97.5], axis=0)
NUM["chairs_2026"] = {"n": len(dec), "accepted": int(dec.acc.sum()), "erased_raise": int((dec.d > 0).sum()), "w": [e[0], l[0], h[0]], "b_m0": [e[1], l[1], h[1]], "b_d": [e[2], l[2], h[2]]}
print("chairs' revealed weight (logit):", np.round(NUM["chairs_2026"]["w"], 4), "| recorded earlier:", np.round(NUM["chairs_2026_recorded"]["lam"], 4))
band = dec[(dec.m0 >= 5.0) & (dec.m0 < 5.5)]
NUM["chairs_2026"]["band_5_55"] = {"no_change": [float(band[band.d == 0].acc.mean()), int((band.d == 0).sum())], "erased_raise": [float(band[band.d > 0].acc.mean()), int((band.d > 0).sum())]}
print("initial mean in [5.0,5.5): acceptance without change %.4f (n=%d); with erased raise %.4f (n=%d)" % (band[band.d == 0].acc.mean(), (band.d == 0).sum(), band[band.d > 0].acc.mean(), (band.d > 0).sum()))
M = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb"))["M"]; M26 = M[M.year == 2026].copy()
def fp(df):
    g = df.status; m0 = dm(df.m0, g); d = dm(df.d, g); yv = dm(df["pub"], g); bb = np.linalg.lstsq(np.c_[m0, d], yv, rcond=None)[0]; return bb[1] / bb[0], bb[1] - bb[0], bb[0], bb[1]
e = fp(M26); dr = np.array([fp(M26.iloc[rng.integers(0, len(M26), len(M26))]) for _ in range(1000)]); l, h = np.percentile(dr, [2.5, 97.5], axis=0)
NUM["pub_2026_erased"] = {"n": len(M26), "published": float(M26["pub"].mean()), "lam": [e[0], l[0], h[0]], "theta": [e[1], l[1], h[1]], "b0": [e[2], l[2], h[2]], "b1": [e[3], l[3], h[3]]}
print("2026 non-accepted, later publication in 2026 venues: n=%d, published %.4f, lam %.3f [%.3f, %.3f], b1 %.4f [%.4f, %.4f]" % (len(M26), M26["pub"].mean(), e[0], l[0], h[0], e[3], l[3], h[3]))
# descriptive counts for the data section
TAB = pickle.load(open(os.path.join(C, "audit_tab.pkl"), "rb"))["TAB"]; ALL = pd.concat(TAB.values()); ALL["d"] = ALL.m1 - ALL.m0
NUM["desc"] = {"n_all": len(ALL), "by_cohort": ALL.groupby("year").size().to_dict(), "mean_d": float(ALL.d.mean()), "sh_changed": float((ALL.d != 0).mean()), "sh_up": float((ALL.d > 0).mean()), "sh_down": float((ALL.d < 0).mean()),
               "corr_m0_d_within": float(np.corrcoef(dm(ALL.m0, ALL.year), dm(ALL.d, ALL.year))[0, 1]), "sd_m0_within": float(np.std(dm(ALL.m0, ALL.year))), "sd_d_within": float(np.std(dm(ALL.d, ALL.year))),
               "mean_n0": float(ALL.n0.mean()), "pub_share": 0.23}
print("desc:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in NUM["desc"].items()})
Mp = M[M.year <= 2025]; NUM["desc"]["pub_share"] = float(Mp["pub"].mean()); NUM["desc"]["pub_n_by_cohort"] = Mp.groupby("year").size().to_dict()
json.dump(NUM, open(os.path.join(C, "paper_numbers.json"), "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o), indent=1)
print("saved paper_numbers.json with keys:", list(NUM))
