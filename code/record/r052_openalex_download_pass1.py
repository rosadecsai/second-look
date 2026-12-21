# Record of the analysis, cell 52 of the notebook (2026-12-18 20:07 UTC+1).
# OpenAlex download, first batch of title searches (openalex_job.py).
# Reads: openalex_plan.json.  Writes: openalex_state.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import time
t0 = time.time(); st = load_state()
made = run_queue(st, search_openalex, max_calls_today=950, pause=0.6, say_every=100)
print(f"minutes: {(time.time() - t0) / 60:.1f}; works stored: {sum(len(b['works']) for b in st['done'])}")
