# Record of the analysis, cell 1 of the notebook (2026-12-18 17:11 UTC+1).
# Load the public ICLR snapshots (Paper Copilot dated history, 2024 onwards) and keep the score panels.
# Reads: public sources.  Writes: iclr_panels.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, collections, math, pickle, time
import numpy as np

D = "/home/claude/data"
FILES = {
    "2027_ini":   "snap/iclr2027_1106.json",        # captura 6-nov-2026 (reviews recién publicadas)
    "2027_fin":   "paperlists/iclr2027_lfs.json",   # captura 12-dic-2026
    "2026_1112":  "snap/iclr2026_1112.json",        # 12-nov-2025 (inicio de la discusión)
    "2026_1126":  "snap/iclr2026_1126.json",        # 26-nov-2025 (víspera del aviso de la filtración)
    "2026_1203":  "snap/iclr2026_1203.json",        # 3-dic-2025 (tras la reversión)
    "2026_fin":   "paperlists/iclr2026_lfs.json",   # registro final con decisiones
    "2025_fin":   "paperlists/iclr2025_lfs.json",
    "2024_fin":   "paperlists/repo/iclr/iclr2024.json",
    "ins2024":    "iclr-insights/dataset/iclr2024_threshold6_7407_reviewers.json",
    "ins2025":    "iclr-insights/dataset/iclr2025_threshold6_11677_reviewers.json",
    "a4s":        "paperlists/repo/agents4science/agents4science2025.json",
}
missing = [k for k, p in FILES.items() if not os.path.exists(os.path.join(D, p))]
print("ficheros que faltan:", missing)
if missing:
    raise SystemExit("No se ven los ficheros de entrada desde esta celda")

def fnum(x):
    try:
        return float(x)
    except Exception:
        return None

def load_panel(path):
    """artículo -> {status, revs: {id_revisor: (nota, confianza)}}"""
    out = {}
    n_rev = 0
    for p in json.load(open(path, encoding="utf-8")):
        ids = (p.get("reviewers") or "").split(";") if p.get("reviewers") else []
        rs = (p.get("rating") or p.get("recommendation") or "")
        cs = (p.get("confidence") or "")
        revs = {}
        if ids and rs and cs:
            rs = rs.split(";"); cs = cs.split(";")
            if len(ids) == len(rs) == len(cs):
                for i, rid in enumerate(ids):
                    revs[rid] = (fnum(rs[i]), fnum(cs[i]))
        n_rev += len(revs)
        out[p.get("id")] = {"status": p.get("status"), "revs": revs, "gs": fnum(p.get("gs_citation"))}
    return out, n_rev

t0 = time.time()
S = {}
for k in ["2027_ini", "2027_fin", "2026_1112", "2026_1126", "2026_1203", "2026_fin", "2025_fin", "2024_fin"]:
    S[k], n = load_panel(os.path.join(D, FILES[k]))
    print(f"{k:10s} artículos {len(S[k]):6d}  informes {n:7d}  ({time.time()-t0:.0f} s)")
INS = {y: json.load(open(os.path.join(D, FILES[f"ins{y}"]), encoding="utf-8")) for y in (2024, 2025)}
A4S = json.load(open(os.path.join(D, FILES["a4s"]), encoding="utf-8"))
print("iclr-insights:", {y: len(v) for y, v in INS.items()}, " agents4science:", len(A4S))

cache = os.path.join(os.environ["CS_WORKDIR"], ".cache")
os.makedirs(cache, exist_ok=True)
with open(os.path.join(cache, "iclr_panels.pkl"), "wb") as fh:
    pickle.dump({"S": S, "INS": INS, "A4S": A4S}, fh, protocol=4)
print("guardado en .cache/iclr_panels.pkl")
