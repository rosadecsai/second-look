"""Run the analysis scripts in order, each in its own Python process, then compare.

    python code/run_all.py            # all scripts (about 20 minutes)
    python code/run_all.py 10 11 12   # only the scripts whose numbers are given

Results go to output/; code/check_results.py then compares them with results/.
"""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
scripts = sorted(glob.glob(os.path.join(HERE, "analysis", "[0-9][0-9]_*.py")))
if len(sys.argv) > 1:
    scripts = [s for s in scripts if os.path.basename(s)[:2] in sys.argv[1:]]
for s in scripts:
    t0 = time.time()
    print(f"==== {os.path.basename(s)}", flush=True)
    r = subprocess.run([sys.executable, s], cwd=os.path.dirname(HERE))
    print(f"==== {os.path.basename(s)}: exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)
sys.exit(subprocess.run([sys.executable, os.path.join(HERE, "check_results.py")]).returncode)
