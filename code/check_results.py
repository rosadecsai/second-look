"""Compare the results that the scripts wrote to output/ with the published ones in results/.

Every number in every file written by the scripts is compared; a relative difference
above 1e-9 (from a different machine's arithmetic) is reported, and so is any key that
one file has and the other lacks.
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, RES = os.path.join(ROOT, "output"), os.path.join(ROOT, "results")

# Entries that the article does not report and that can differ from run to run: a count model with
# the full set of controls whose bootstrap replications do not all converge (the article reports
# the count model with lighter controls, in paper_numbers_v14_more.json).  Differences here are
# listed but not counted.
UNSTABLE = {"paper_numbers_v14_checks.json": ("/poisson_equal_final/accepted/both", "/poisson_equal_final/rejected/both")}


def compare(a, b, path, bad):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                bad.append(f"{path}/{k}: only in {'results' if k in b else 'output'}")
            else:
                compare(a[k], b[k], f"{path}/{k}", bad)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            bad.append(f"{path}: lengths {len(a)} and {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", bad)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9 * max(abs(a), abs(b))):
            bad.append(f"{path}: {a!r} against {b!r}")
    elif a != b:
        bad.append(f"{path}: {str(a)[:60]!r} against {str(b)[:60]!r}")


files = sorted(f for f in os.listdir(OUT) if f.endswith(".json")) if os.path.isdir(OUT) else []
if not files:
    sys.exit("No results in output/: run code/run_all.py first.")
total = 0
for f in files:
    bad = []
    compare(json.load(open(os.path.join(OUT, f))), json.load(open(os.path.join(RES, f))), "", bad)
    known = [b for b in bad if b.startswith(UNSTABLE.get(f, ("\0",)))]
    bad = [b for b in bad if b not in known]
    total += len(bad)
    status = ("identical" if not known else f"reproduced; {len(known)} differences in entries that can vary (not reported in the article)") if not bad else f"{len(bad)} differences"
    print(f"{f:40s} {status}")
    for line in bad[:10] + known:
        print("    ", line)
print("all results reproduced" if total == 0 else f"{total} differences")
sys.exit(1 if total else 0)
