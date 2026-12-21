# Record of the analysis, cell 14 of the notebook (2026-12-18 17:48 UTC+1).
# Later-acceptance yardstick and a control for the authors' prestige.
# Reads: audit_pub.pkl, audit_tab.pkl.  Writes: audit_res4.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json, pickle, math, collections
import numpy as np, pandas as pd
D = "/home/claude/data"; CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
pk = pickle.load(open(os.path.join(CACHE, "audit_pub.pkl"), "rb")); M, sd0 = pk["M"].copy(), pk["sd0"]
rng = np.random.default_rng(23)
M["pub"] = (((M.cos >= 0.55) & (M.shared > 0)) | (M.exact & (M.exact_shared > 0))).astype(float)
M["d"] = M.m1 - M.m0; M["m0s"] = M.m0 / M.year.map(sd0); M["ds"] = M.d / M.year.map(sd0); M["m1s"] = M.m0s + M.ds
M["bin"] = np.floor(M.m1s / 0.25); M["bin0"] = np.floor(M.m0s / 0.25)
print("=== Publicación posterior en alguno de 20 congresos (hasta dos años después), artículos no aceptados en ICLR")
print(M.groupby("year").agg(n=("pub", "size"), publicados=("pub", "sum"), tasa=("pub", "mean"), con_subida=("d", lambda s: int((s > 1e-9).sum()))).round(3).to_string())
print("destinos más frecuentes:", dict(collections.Counter(M[M.pub == 1].venue).most_common(8)))

def within(df, ycol, xcols, gcols, B=500):
    g = df.groupby(gcols, sort=False).ngroup().values; Zm = df[[ycol] + xcols].values.astype(float)
    def est(idx):
        ZZ = Zm[idx]; Zd = ZZ - pd.DataFrame(ZZ).groupby(g[idx]).transform("mean").values
        return np.linalg.lstsq(Zd[:, 1:], Zd[:, 0], rcond=None)[0]
    b = est(np.arange(len(df))); bs = np.array([est(rng.integers(0, len(df), len(df)))[0] for _ in range(B)])
    return b, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def ratio(df, B=500):
    g = ["year", "status"]; Zm = df[["pub", "m0s", "ds"]].values.astype(float); gi = df.groupby(g, sort=False).ngroup().values
    def est(idx):
        ZZ = Zm[idx]; Zd = ZZ - pd.DataFrame(ZZ).groupby(gi[idx]).transform("mean").values
        return np.linalg.lstsq(Zd[:, 1:], Zd[:, 0], rcond=None)[0]
    b = est(np.arange(len(df))); bs = [(lambda q: q[1] / q[0])(est(rng.integers(0, len(df), len(df)))) for _ in range(B)]
    return b[0], b[1], b[1] / b[0], np.percentile(bs, 2.5), np.percentile(bs, 97.5)
for name, df in [("2021-2025 (ciclos completos)", M[M.year <= 2025]), ("solo rechazados 2021-2025", M[(M.year <= 2025) & (M.status == "Reject")]),
                 ("2026 (cambios borrados; destino: congresos de 2026)", M[M.year == 2026]), ("2026, solo rechazados", M[(M.year == 2026) & (M.status == "Reject")])]:
    b0, bd, lam, lo, hi = ratio(df)
    th, tlo, thi = within(df, "pub", ["ds"], ["year", "status", "bin"]); ka, klo, khi = within(df, "pub", ["ds"], ["year", "status", "bin0"])
    print(f"\n{name}: n={len(df)}; publicados después {df.pub.mean():.1%}; con subida {int((df.d > 1e-9).sum())}"
          f"\n   prob. de publicar ~ inicial + cambio (en DT de la nota): coef. {b0:.3f} y {bd:.3f} -> lambda {lam:.2f} [IC95 {lo:.2f}, {hi:.2f}]"
          f"\n   a igual nota FINAL: theta = {th[0]:+.4f} [IC95 {tlo:+.4f}, {thi:+.4f}]  |  a igual nota INICIAL: kappa = {ka[0]:+.4f} [IC95 {klo:+.4f}, {khi:+.4f}]")
for y in (2021, 2022, 2023, 2024, 2025):
    df = M[M.year == y]; b0, bd, lam, lo, hi = ratio(df, B=300); print(f"   ICLR {y}: n={len(df):5d}  publicados {df.pub.mean():.1%}  lambda {lam:5.2f} [IC95 {lo:5.2f}, {hi:5.2f}]")

# ---------- control de prestigio en la prueba de las citas: productividad previa de los autores
print("\n=== Citas, a igual nota final: añadir la productividad de los autores como control")
P = pickle.load(open(os.path.join(CACHE, "audit_res2.pkl"), "rb"))["P"]
POOL = pickle.load(open(os.path.join(CACHE, "accepted_pool.pkl"), "rb"))
cnt = collections.Counter(a for p in POOL for a in p["authors"])           # artículos aceptados por nombre de autor, 2021-2026, 20 congresos
FILES = {2021: "paperlists/repo/iclr/iclr2021.json", 2022: "paperlists/repo/iclr/iclr2022.json", 2023: "paperlists/repo/iclr/iclr2023.json", 2024: "paperlists/repo/iclr/iclr2024.json"}
AU = {}
for y, f in FILES.items():
    for p in json.load(open(f"{D}/{f}", encoding="utf-8")):
        AU[p.get("id")] = [a.strip().lower() for a in (p.get("author") or "").replace(",", ";").split(";") if a.strip()]
V = P[P.year <= 2024].copy()
V["amax"] = [math.log1p(max([cnt[a] for a in AU.get(i, [])], default=0)) for i in V.index]
V["amean"] = [math.log1p(np.mean([cnt[a] for a in AU.get(i, [])]) if AU.get(i) else 0) for i in V.index]
V["lgsv"] = np.log1p(V.gsv.clip(lower=0).fillna(0))
V["bin"] = np.floor(V.m1 / 0.25)
G = ["year", "bin", "tier", "acc"]
base = ["lna", "us", "cn"] + [f"inst{j}" for j in range(30)]
for name, ctrl in [("sin controles", []), ("+ instituciones, país, nº de autores", base), ("+ productividad de los autores (máx. y media)", base + ["amax", "amean"]),
                   ("+ nº de versiones en Google Scholar", base + ["amax", "amean", "lgsv"])]:
    b, lo, hi = within(V, "lc", ["d"] + ctrl, G, B=400); print(f"   {name:48s} theta = {b[0]:+.3f} [IC95 {lo:+.3f}, {hi:+.3f}]  -> {math.expm1(b[0]):+.1%} de citas por punto subido")
print("   (correlación de la productividad máxima de los autores con: nota inicial", round(np.corrcoef(V.amax, V.m0)[0, 1], 3), "| cambio", round(np.corrcoef(V.amax, V.d)[0, 1], 3), "| log citas", round(np.corrcoef(V.amax, V.lc)[0, 1], 3), ")")
pickle.dump({"M": M, "V": V}, open(os.path.join(CACHE, "audit_res4.pkl"), "wb"), protocol=4)
