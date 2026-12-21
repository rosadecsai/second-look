# Record of the analysis, cell 5 of the notebook (2026-12-18 17:39 UTC+1).
# One table per paper for ICLR 2021-2025: mean first-look and final score, decision, citations.
# Reads: public sources.  Writes: audit_tab.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, ast, math, collections, pickle, re
import numpy as np, pandas as pd

D = "/home/claude/data"
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); os.makedirs(CACHE, exist_ok=True)
ACC = ("Poster", "Oral", "Spotlight", "Top-5%", "Top-25%", "Notable-top-5%", "Notable-top-25%")

def fnum(x):
    try:
        return float(x)
    except Exception:
        return None

def read_pl(path):
    """paperlists: una fila por artículo"""
    rows = []
    for p in json.load(open(path, encoding="utf-8")):
        r = p.get("rating") or p.get("recommendation") or ""
        fin = [fnum(x) for x in r.split(";")] if r else []
        fin = [x for x in fin if x is not None]
        rows.append(dict(id=p.get("id"), title=p.get("title") or "", abstract=p.get("abstract") or "", status=p.get("status") or "",
                         fin=fin, gs=fnum(p.get("gs_citation")), gsv=fnum(p.get("gs_version_total")),
                         n_auth=len([a for a in (p.get("author") or "").split(";") if a.strip()]),
                         area=p.get("primary_area") or "", aff=p.get("aff_unique_norm") or "", country=p.get("aff_country_unique") or ""))
    return pd.DataFrame(rows).drop_duplicates("id").set_index("id")

PL = {2021: read_pl(f"{D}/paperlists/repo/iclr/iclr2021.json"), 2022: read_pl(f"{D}/paperlists/repo/iclr/iclr2022.json"),
      2023: read_pl(f"{D}/paperlists/repo/iclr/iclr2023.json"), 2024: read_pl(f"{D}/paperlists/repo/iclr/iclr2024.json"),
      2025: read_pl(f"{D}/paperlists/iclr2025_lfs.json")}
for y, df in PL.items():
    print(y, "artículos", len(df), "| estados:", dict(collections.Counter(df.status).most_common(8)), "| con citas>=0:", int((df.gs >= 0).sum()), "| área informada:", int((df.area != "").sum()))

# ---------- notas iniciales
INIT = {}
t = pd.read_csv(f"{D}/older/ICLR2021-OpenReviewData/ratings.20201111.tsv", sep="\t", index_col=0)
INIT[2021] = {i: [float(v) for v in r.values if pd.notna(v)] for i, r in t.iterrows()}
t = pd.read_csv(f"{D}/older/iclr2022_ratings_20211111.tsv", sep="\t", index_col=0)
INIT[2022] = {i: [float(v) for v in r.drop(labels=["decision"]).values if pd.notna(v)] for i, r in t.iterrows()}
t = pd.read_csv(f"{D}/older/ICLR2023-OpenReviewData/data/iclr2023_20221105.csv")
INIT[2023] = {r.id: [float(v) for v in ast.literal_eval(r.ratings)] for r in t.itertuples()}
t23f = pd.read_csv(f"{D}/older/ICLR2023-OpenReviewData/data/iclr2023_20230210.csv")
FIN23_repo = {r.id: [float(v) for v in ast.literal_eval(r.ratings)] for r in t23f.itertuples()}
INS = {y: json.load(open(f"{D}/iclr-insights/dataset/iclr{y}_threshold6_{n}_reviewers.json", encoding="utf-8")) for y, n in ((2024, 7407), (2025, 11677))}
PAIR = {}
for y in (2024, 2025):
    INIT[y] = {}; PAIR[y] = {}
    for t_ in INS[y]:
        a = []; b = []
        for rv in t_["review"].values():
            try:
                x0, x1 = [float(v) for v in rv["rating"].split(";")]
            except Exception:
                continue
            a.append(x0); b.append(x1)
        if a:
            INIT[y][t_["id"]] = a; PAIR[y][t_["id"]] = (a, b, t_["tracing_score"])

# ---------- comprobación de alineación: ¿coincide la lista de notas iniciales con la final del mismo id?
def same_share(init, fin):
    k = [i for i in init if i in fin and len(fin[i]) > 0]
    eq = sum(sorted(init[i]) == sorted(fin[i]) for i in k)
    return len(k), eq / max(len(k), 1)
for y in (2021, 2022, 2023):
    n, s = same_share(INIT[y], PL[y].fin.to_dict())
    print(f"{y}: inicial (repositorio) frente a final (paperlists): {n} artículos comunes; listas de notas idénticas en {s:.1%}")
n, s = same_share(FIN23_repo, PL[2023].fin.to_dict()); print(f"2023: fichero 'final' de fedebotu (10-feb-2023) frente a paperlists por id: idénticas en {s:.1%}")
ids_i = list(pd.read_csv(f"{D}/older/ICLR2023-OpenReviewData/data/iclr2023_20221105.csv").id); fin_lists = [[float(v) for v in ast.literal_eval(x)] for x in t23f.ratings]
shift = {ids_i[k]: fin_lists[k] for k in range(min(len(ids_i), len(fin_lists)))}
n, s = same_share(shift, PL[2023].fin.to_dict()); print(f"2023: ese mismo fichero reasignando cada fila al id de la misma posición del fichero inicial: idénticas en {s:.1%}")

# ---------- tabla por artículo
def tier(st):
    s = st.lower()
    if "oral" in s or "top-5" in s: return "oral"
    if "spotlight" in s or "top-25" in s: return "spotlight"
    if "poster" in s: return "poster"
    return ""
TAB = {}
for y in (2021, 2022, 2023, 2024, 2025):
    rows = []
    for i, a in INIT[y].items():
        if i not in PL[y].index or not a:
            continue
        p = PL[y].loc[i]
        if y in PAIR:
            a, b, tr = PAIR[y][i]
        else:
            b, tr = list(p.fin), np.nan
        if not b:
            continue
        st = p.status; acc = 1 if tier(st) else (0 if st == "Reject" else np.nan)
        rows.append(dict(id=i, year=y, m0=np.mean(a), n0=len(a), m1=np.mean(b), n1=len(b), status=st, acc=acc, tier=tier(st), tr=tr,
                         gs=p.gs, gsv=p.gsv, n_auth=p.n_auth, area=p.area, aff=p.aff, country=p.country))
    TAB[y] = pd.DataFrame(rows).set_index("id"); T = TAB[y]
    print(f"{y}: filas {len(T)}; decididos {int(T.acc.notna().sum())}; aceptados {int((T.acc == 1).sum())}; mismo nº de informes en ambas capturas {np.mean(T.n0 == T.n1):.1%}; media cambió {np.mean((T.m1 - T.m0).abs() > 1e-9):.1%}; corr(m0, m1) {np.corrcoef(T.m0, T.m1)[0,1]:.3f}")
pickle.dump({"TAB": TAB, "PLmeta": {y: PL[y][["title", "abstract", "status"]] for y in PL}}, open(os.path.join(CACHE, "audit_tab.pkl"), "wb"), protocol=4)
print("guardado .cache/audit_tab.pkl")
