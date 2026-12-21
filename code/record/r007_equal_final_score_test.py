# Record of the analysis, cell 7 of the notebook (2026-12-18 17:41 UTC+1).
# The test at equal final score: do papers whose score rose receive fewer citations?
# Reads: audit_tab.pkl.  Writes: audit_res2.pkl.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, pickle, math, collections
import numpy as np, pandas as pd
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
TAB = pickle.load(open(os.path.join(CACHE, "audit_tab.pkl"), "rb"))["TAB"]
rng = np.random.default_rng(7)

def prep(y):
    T = TAB[y].copy(); T = T[T.acc.notna() & (T.gs >= 0) & (T.n0 >= 3) & (T.n1 >= 3) & (T.n0 == T.n1)]
    T["d"] = T.m1 - T.m0; T["lc"] = np.log1p(T.gs); T["up"] = (T.d > 1e-9).astype(float); T["dn"] = (T.d < -1e-9).astype(float)
    T["pct"] = T.groupby("acc").lc.rank(pct=True)          # rango percentil de citas dentro de aceptados / rechazados
    T["top10"] = (T.groupby("acc").gs.rank(pct=True) > 0.9).astype(float)
    T["lna"] = np.log1p(T.n_auth.clip(lower=0))
    return T
P = pd.concat([prep(y) for y in (2021, 2022, 2023, 2024, 2025)])
# proxy de prestigio: instituciones con más artículos (cualquier autor), 30 indicadores
inst = collections.Counter(i.strip() for s in P.aff for i in set(str(s).split(";")) if i.strip())
TOP = [k for k, _ in inst.most_common(30)]
for j, k in enumerate(TOP):
    P[f"inst{j}"] = P.aff.apply(lambda s, k=k: float(k in {i.strip() for i in str(s).split(";")}))
P["us"] = P.country.apply(lambda s: float("United States" in str(s))); P["cn"] = P.country.apply(lambda s: float("China" in str(s)))
print("instituciones más frecuentes (10 primeras):", TOP[:10])

def within(df, ycol, xcols, gcols, B=400):
    """MCO con efectos fijos de grupo (desmedia dentro de grupo); devuelve coef de xcols[0], IC bootstrap por artículo y n efectivo"""
    g = df.groupby(gcols, sort=False).ngroup().values
    Z = df[[ycol] + xcols].values.astype(float)
    def est(idx):
        gg = g[idx]; ZZ = Z[idx]
        s = pd.DataFrame(ZZ).groupby(gg).transform("mean").values
        Zd = ZZ - s
        b = np.linalg.lstsq(Zd[:, 1:], Zd[:, 0], rcond=None)[0]
        return b
    b = est(np.arange(len(df))); bs = np.array([est(rng.integers(0, len(df), len(df)))[0] for _ in range(B)])
    return b, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def run(df, label, ycol="lc", width=0.25, by="m1", ctrl=None, tier=True, B=400):
    df = df.copy(); df["bin"] = np.floor(df[by] / width)
    g = ["year", "bin"] + (["tier", "acc"] if tier else [])
    b, lo, hi = within(df, ycol, ["d"] + (ctrl or []), g, B=B)
    return dict(label=label, n=len(df), theta=b[0], lo=lo, hi=hi)

V = P[P.year <= 2024]          # 2025 fuera: sus citas son de mayo de 2025
out = []
print("\n=== Prueba 1: a igual nota FINAL (y misma categoría de decisión), efecto de un punto de subida sobre log(1+citas)")
print("    theta = 0: la nota final lo dice todo; theta < 0: lo subido en la discusión vale menos que lo inicial")
for y in (2021, 2022, 2023, 2024, 2025):
    r = run(P[P.year == y], f"ICLR {y}"); out.append(r); print(f"   {r['label']}: n={r['n']:5d}  theta={r['theta']:+.3f} [IC95 {r['lo']:+.3f}, {r['hi']:+.3f}]")
r = run(V, "2021-2024 conjuntas"); out.append(r); print(f"   {r['label']}: n={r['n']}  theta={r['theta']:+.3f} [IC95 {r['lo']:+.3f}, {r['hi']:+.3f}]  -> {math.expm1(r['theta']):+.1%} de citas por punto subido")
base = r
print("\n   Robustez (2021-2024 conjuntas):")
rob = [("solo aceptados", V[V.acc == 1], {}), ("solo rechazados", V[V.acc == 0], {}),
       ("tramos de nota de 0,5", V, dict(width=0.5)), ("tramos de nota de 0,125", V, dict(width=0.125)),
       ("sin condicionar a la decisión", V, dict(tier=False)),
       ("+ nº de autores, EE. UU./China y 30 instituciones", V, dict(ctrl=["lna", "us", "cn"] + [f"inst{j}" for j in range(30)])),
       ("resultado: rango percentil de citas", V, dict(ycol="pct")), ("resultado: estar en el 10 % más citado", V, dict(ycol="top10"))]
for name, df, kw in rob:
    r = run(df, name, **kw); out.append(r); print(f"   {name:52s} n={r['n']:5d}  theta={r['theta']:+.4f} [IC95 {r['lo']:+.4f}, {r['hi']:+.4f}]")
A24 = P[(P.year == 2024)]; A24 = A24[A24.area != ""]
r = run(A24.assign(year=A24.area), "2024, además dentro de la misma área temática"); out.append(r); print(f"   {r['label']:52s} n={r['n']:5d}  theta={r['theta']:+.4f} [IC95 {r['lo']:+.4f}, {r['hi']:+.4f}]")

print("\n=== Prueba 2 (espejo): a igual nota INICIAL, efecto de un punto de subida sobre log(1+citas)")
print("    kappa = 0: los cambios no llevan información; kappa > 0: algo llevan")
for name, df, kw in [("2021-2024 conjuntas, misma categoría", V, {}), ("solo aceptados", V[V.acc == 1], {}), ("solo rechazados", V[V.acc == 0], {}), ("sin condicionar a la decisión", V, dict(tier=False))]:
    r = run(df, name, by="m0", **kw); print(f"   {name:40s} n={r['n']:5d}  kappa={r['theta']:+.3f} [IC95 {r['lo']:+.3f}, {r['hi']:+.3f}]")

# pendiente local de las citas respecto a la nota final (para traducir theta a lambda)
def slope(df, tier=True):
    g = ["year"] + (["tier", "acc"] if tier else [])
    b, lo, hi = within(df, "lc", ["m1"], g, B=200); return b[0]
bet = slope(V); print(f"\npendiente de log(1+citas) respecto a la nota final, dentro de categoría: {bet:.3f} por punto -> lambda implícita = 1 + theta/pendiente = {1 + base['theta']/bet:.2f}")
print("subidas/bajadas en la muestra 2021-2024:", int(V.up.sum()), "artículos con media al alza,", int(V.dn.sum()), "a la baja,", int(len(V) - V.up.sum() - V.dn.sum()), "sin cambio")
pickle.dump({"P": P, "out": out}, open(os.path.join(CACHE, "audit_res2.pkl"), "wb"), protocol=4)
