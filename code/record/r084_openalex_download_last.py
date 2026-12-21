# Record of the analysis, cell 84 of the notebook (2026-12-20 01:11 UTC+1).
# Last OpenAlex batch: abstract searches of the rejected papers still missing.
# Reads: openalex_state.json.  Writes: openalex_state.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import glob as _glob, os, pathlib, json, collections, time
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
_helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-lit-review/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
_helper = pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found")
LITREV_DIR = str(_helper.parent)
exec(_helper.read_text())
exec(open(os.path.join(os.environ["CS_WORKDIR"], ".cache", "openalex_job.py")).read())
P = json.load(open(PLAN)); st = load_state()
import datetime as _dt
print("UTC now:", _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "| state: done", len(st["done"]), "| queue", len(st["queue"]), "| kinds in queue", dict(collections.Counter(b["kind"] for b in st["queue"])), "| calls by day", st["calls_by_day"])
t0 = time.time(); made = run_queue(st, search_openalex, max_calls_today=950, pause=0.6, say_every=40)
print(f"minutes: {(time.time() - t0) / 60:.1f} | calls by day {st['calls_by_day']} | queue left {len(st['queue'])}")
