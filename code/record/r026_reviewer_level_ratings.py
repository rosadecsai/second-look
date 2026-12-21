# Record of the analysis, cell 26 of the notebook (2026-12-18 18:31 UTC+1).
# Ratings and sub-scores of each reviewer before and after discussion (ICLR 2024-2025).
# Reads: iclr_panels.pkl.  Writes: rev_long.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, collections
import numpy as np, pandas as pd
W = os.environ["CS_WORKDIR"]; C = os.path.join(W, ".cache")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
pan = pickle.load(open(os.path.join(C, "iclr_panels.pkl"), "rb")); INS = pan["INS"]
def num(s):
    try: return float(s)
    except Exception: return np.nan
REV = {}
for y in (2024, 2025):
    keyc = collections.Counter(); rows = []
    for p in INS[y]:
        for rid, r in p["review"].items():
            keyc.update(r.keys())
            row = {"id": p["id"], "rid": rid, "tr": p.get("tracing_score")}
            for k, v in r.items():
                a = str(v).split(";")
                row[k + "0"] = num(a[0]); row[k + "1"] = num(a[-1]); row[k + "_n"] = len(a)
            rows.append(row)
    df = pd.DataFrame(rows); REV[y] = df
    print(y, "papers", len(INS[y]), "reviews", len(df), "| keys:", dict(keyc))
    print("   tracing_score:", df.drop_duplicates("id").tr.value_counts().sort_index().to_dict())
    subs = [k for k in keyc if k not in ("rating", "confidence")]
    ok = df.dropna(subset=["rating0", "rating1"])
    print("   reviews with both ratings:", len(ok), "| rating changed: %.4f (up %.4f, down %.4f)" % ((ok.rating1 != ok.rating0).mean(), (ok.rating1 > ok.rating0).mean(), (ok.rating1 < ok.rating0).mean()))
    print("   confidence changed: %.4f" % (ok.confidence1 != ok.confidence0).mean())
    ch = ok[ok.rating1 != ok.rating0]; up = ok[ok.rating1 > ok.rating0]; st = ok[ok.rating1 == ok.rating0]
    print("   among rating changers (n=%d): confidence unchanged %.4f, up %.4f, down %.4f" % (len(ch), (ch.confidence1 == ch.confidence0).mean(), (ch.confidence1 > ch.confidence0).mean(), (ch.confidence1 < ch.confidence0).mean()))
    print("   among non-changers (n=%d): confidence changed %.4f" % (len(st), (st.confidence1 != st.confidence0).mean()))
    for s in subs:
        a0, a1 = s + "0", s + "1"
        print(f"   {s:18s} scale {sorted(ok[a0].dropna().unique())[:8]} | changed all {np.mean(ok[a1] != ok[a0]):.4f} | among rating-raisers: up {np.mean(up[a1] > up[a0]):.4f}, down {np.mean(up[a1] < up[a0]):.4f}, mean change {np.mean(up[a1] - up[a0]):.4f} | among non-changers: changed {np.mean(st[a1] != st[a0]):.4f}")
    print("   mean rating change among raisers: %.3f" % (up.rating1 - up.rating0).mean())
    # P(change | initial confidence)
    print("   P(rating change | initial confidence):", ok.groupby("confidence0").apply(lambda g: round((g.rating1 != g.rating0).mean(), 4)).to_dict(), "| n:", ok.groupby("confidence0").size().to_dict())
pickle.dump(REV, open(os.path.join(C, "rev_long.pkl"), "wb"))
