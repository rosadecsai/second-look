"""Difference between accepted and rejected papers in what a gained point predicts about
citations, in the whole sample and far from the bar.

Writes output/paper_numbers_cit_final_d.json.

This is the analysis code as it was run on 20 December 2026, unchanged except for the lines
that read the working tables (now rebuilt from data/ by common.load) and the output folder.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load, OUT
import os, pickle, json
import numpy as np, pandas as pd
C = OUT
J = load("openalex_final_join.pkl"); j, t5 = J["j"].copy(), J["t5"].copy()
for df in (j, t5): df["acc"] = (df.status != "Reject").astype(int); df["m1"] = df.m0 + df.d; df["b"] = np.round(df.m1 / 0.25).astype(int)
cols = ["id", "year", "status", "acc", "m0", "d", "m1", "oa", "b", "found"]; ALL = pd.concat([j[cols], t5[cols]], ignore_index=True)
hi = {2021: 7.0, 2022: 6.75, 2023: 6.75, 2024: 7.0, 2025: 7.0}; lo = {2021: 5.0, 2022: 4.75, 2023: 4.75, 2024: 4.75, 2025: 4.75}     # bin limits printed by the cell that defined them on all decided papers
ALL["safe"] = (ALL.acc == 1) & (ALL.b >= ALL.year.map(hi) / 0.25); ALL["far"] = (ALL.acc == 0) & (ALL.b <= ALL.year.map(lo) / 0.25)
print("far above the bar:", int(ALL.safe.sum()), "| far below:", int(ALL.far.sum()), "| lowest final score far above, by edition:", ALL[ALL.safe].groupby("year").m1.min().round(2).to_dict(), "| highest far below:", ALL[ALL.far].groupby("year").m1.max().round(2).to_dict())
assert int(ALL.safe.sum()) == 2927 and int(ALL.far.sum()) == 6775
def gcode(df, cs): return pd.factorize(pd.MultiIndex.from_frame(df[cs].astype(str)))[0]
def fit(s):
    g = gcode(s, ["year", "status"]); ng = g.max() + 1; cnt = np.bincount(g, minlength=ng).astype(float); dm = lambda x: x - (np.bincount(g, weights=x, minlength=ng) / cnt)[g]
    return np.linalg.lstsq(np.column_stack([dm(s.m0.values), dm(s.d.values)]), dm(s.oa.values.astype(float)), rcond=None)[0]
def contrast(A, R, reps=1000, seed=31):
    A = A.reset_index(drop=True); R = R.reset_index(drop=True); rng = np.random.default_rng(seed)
    def draw(s):
        yrs = s.year.values; return s.iloc[np.concatenate([rng.choice(i, len(i)) for i in [np.flatnonzero(yrs == v) for v in np.unique(yrs)]])]
    a, r = fit(A), fit(R); bs = np.array([np.concatenate([fit(draw(A)), fit(draw(R))]) for _ in range(reps)]); q = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
    return {"n_accepted": len(A), "n_rejected": len(R), "revised_point_accepted": [round(float(a[1]), 3)] + q(bs[:, 1]), "revised_point_rejected": [round(float(r[1]), 3)] + q(bs[:, 3]), "difference_revised_point": [round(float(r[1] - a[1]), 3)] + q(bs[:, 3] - bs[:, 1]),
            "value_accepted": [round(float(a[1] / a[0]), 3)] + q(bs[:, 1] / bs[:, 0]), "value_rejected": [round(float(r[1] / r[0]), 3)] + q(bs[:, 3] / bs[:, 2]), "difference_value": [round(float(r[1] / r[0] - a[1] / a[0]), 3)] + q(bs[:, 3] / bs[:, 2] - bs[:, 1] / bs[:, 0]),
            "share_draws_rejected_above_accepted": round(float((bs[:, 3] / bs[:, 2] > bs[:, 1] / bs[:, 0]).mean()), 3), "share_draws_revised_point_rejected_above": round(float((bs[:, 3] > bs[:, 1]).mean()), 3)}
K = {"all": contrast(ALL[ALL.acc == 1], ALL[ALL.acc == 0]), "far_from_the_bar": contrast(ALL[ALL.safe], ALL[ALL.far]), "located_only": contrast(ALL[(ALL.acc == 1) & ALL.found.astype(bool)], ALL[(ALL.acc == 0) & ALL.found.astype(bool)])}
for k, v in K.items(): print(k, "->", json.dumps(v))
json.dump(K, open(os.path.join(C, "paper_numbers_cit_final_d.json"), "w"), indent=1)
