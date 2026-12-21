# Record of the analysis, cell 37 of the notebook (2026-12-18 18:43 UTC+1).
# Numbers of the data section: venues of the matching, value by cohort, counts.
# Reads: accepted_pool.pkl, audit_res2.pkl, audit_res4.pkl.  Writes: paper_numbers.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, json, collections
import numpy as np, pandas as pd
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache")
def dm(x, g):
    x = np.asarray(x, float); return x - pd.Series(x).groupby(np.asarray(g)).transform("mean").values
pool = pickle.load(open(os.path.join(C, "accepted_pool.pkl"), "rb"))
vc = collections.Counter((p["venue"], p["year"]) for p in pool); ven = collections.Counter(p["venue"] for p in pool)
print("accepted pool:", len(pool), "| venues:", len(ven)); print(dict(sorted(ven.items(), key=lambda kv: -kv[1])))
print("years:", dict(sorted(collections.Counter(p["year"] for p in pool).items())))
M = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb"))["M"]; Mp = M[M.year <= 2025].copy()
print("non-accepted 2021-2025:", len(Mp), Mp.status.value_counts().to_dict(), "| later accepted:", round(Mp["pub"].mean(), 4), "| by cohort n:", Mp.groupby("year").size().to_dict(), "| by cohort share:", Mp.groupby("year")["pub"].mean().round(3).to_dict())
print("where later accepted (top):", Mp[Mp["pub"] == 1].venue.value_counts().head(12).to_dict())
print("years of later acceptance minus ICLR year:", (Mp[Mp["pub"] == 1].vyear - Mp[Mp["pub"] == 1].year).value_counts().sort_index().to_dict())
per = {}
for y, g in Mp.groupby("year"):
    m0 = dm(g.m0, g.status); d = dm(g.d, g.status); yv = dm(g["pub"], g.status); bb = np.linalg.lstsq(np.c_[m0, d], yv, rcond=None)[0]; per[int(y)] = round(float(bb[1] / bb[0]), 3)
print("lambda later acceptance by cohort (within decision category):", per)
V = pickle.load(open(os.path.join(C, "audit_res4.pkl"), "rb"))["V"]
perc = {}
for y, g in V.groupby("year"):
    m0 = dm(g.m0, g.tier); d = dm(g.d, g.tier); yv = dm(g.lc, g.tier); bb = np.linalg.lstsq(np.c_[m0, d], yv, rcond=None)[0]; perc[int(y)] = round(float(bb[1] / bb[0]), 3)
print("lambda citations by cohort (within decision category):", perc, "| median citations accepted by cohort:", V[V.acc == 1].groupby("year").gs.median().to_dict(), "| rejected:", V[V.acc == 0].groupby("year").gs.median().to_dict())
d2 = pickle.load(open(os.path.join(C, "audit_res2.pkl"), "rb"))
for o in d2["out"]:
    if o["label"] in ("2021-2024 conjuntas", "solo rechazados", "solo aceptados"): print(o["label"], round(float(o["theta"]), 4), round(float(o["lo"]), 4), round(float(o["hi"]), 4), o["n"])
NUM = json.load(open(os.path.join(C, "paper_numbers.json")))
NUM["pub_by_cohort"] = per; NUM["cit_by_cohort"] = perc; NUM["venues"] = dict(ven); NUM["pool_n"] = len(pool)
NUM["cit_theta_bins"] = {o["label"]: [float(o["theta"]), float(o["lo"]), float(o["hi"]), int(o["n"])] for o in d2["out"]}
json.dump(NUM, open(os.path.join(C, "paper_numbers.json"), "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o), indent=1)
print("exp(theta_bins) - 1 =", round(float(np.exp(NUM["cit_theta_bins"]["2021-2024 conjuntas"][0]) - 1), 4))
