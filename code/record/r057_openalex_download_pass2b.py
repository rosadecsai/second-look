# Record of the analysis, cell 57 of the notebook (2026-12-19 08:11 UTC+1).
# OpenAlex download: abstract searches for the papers not located.
# Reads: openalex_state.json.  Writes: openalex_state.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

t0 = time.time(); st = load_state()
made = run_queue(st, search_openalex, max_calls_today=950, pause=0.6, say_every=100)
print(f"minutes: {(time.time() - t0) / 60:.1f}; enqueued: {st['enqueued']}; kinds left: {dict(collections.Counter(b['kind'] for b in st['queue']))}")
