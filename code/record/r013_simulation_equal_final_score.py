# Record of the analysis, cell 13 of the notebook (2026-12-18 17:48 UTC+1).
# Simulation: the equal-final-score test is negative only when raises carry no information.
# Reads: -.  Writes: -.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import numpy as np, pandas as pd
rng = np.random.default_rng(1)
N, R = 400_000, 4
LEV = np.array([1, 3, 5, 6, 8, 10.0]); SHARE = np.array([.03, .22, .28, .31, .15, .01])
q = rng.normal(size=N); e = rng.normal(scale=1.7, size=(N, R)); s0 = q[:, None] + e
cut = np.quantile(s0.ravel(), np.cumsum(SHARE)[:-1])
disc = lambda s: LEV[np.searchsorted(cut, s)]
x0 = disc(s0); m0 = x0.mean(1)
print("correlación entre dos revisores (inicial):", round(np.corrcoef(x0[:, 0], x0[:, 1])[0, 1], 3))

def theta_lambda(m0, m1, lc, acc):
    df = pd.DataFrame(dict(m0=m0, d=m1 - m0, lc=lc, acc=acc, bin=np.floor(m1 / 0.25)))
    g = df.groupby(["bin", "acc"])
    yd = df.lc - g.lc.transform("mean"); dd = df.d - g.d.transform("mean")
    th = float((dd * yd).sum() / (dd ** 2).sum())
    ga = df.groupby("acc"); X = np.c_[df.m0 - ga.m0.transform("mean"), df.d - ga.d.transform("mean")]; b = np.linalg.lstsq(X, (df.lc - ga.lc.transform("mean")).values, rcond=None)[0]
    return th, b[1] / b[0]

def scenario(name, kind):
    qo = q.copy()
    if kind == "aprendizaje":                       # quien revisa corrige la mitad de su propio error (arriba o abajo)
        rev = rng.random((N, R)) < 0.25; s1 = np.where(rev, q[:, None] + 0.5 * e, s0)
    else:
        hit = rng.random(N) < 0.45; rev = (rng.random((N, R)) < 0.5) & hit[:, None]
        imp = rng.exponential(0.8, N) * hit; push = rng.exponential(0.8, N) * hit
        if kind == "mejora":      add = imp;  qo = q + imp                 # el artículo mejora de verdad y las notas lo recogen
        if kind == "persuasion":  add = push                              # la nota sube sin relación con la calidad
        if kind == "mezcla":      add = 0.5 * imp + 0.5 * push; qo = q + 0.5 * imp
        s1 = np.where(rev, s0 + add[:, None], s0)
    x1 = disc(s1); m1 = x1.mean(1)
    u = qo + rng.normal(size=N); score = (m1 - m1.mean()) / m1.std() + 0.5 * (u - u.mean()) / u.std()
    acc = (score > np.quantile(score, 0.70)).astype(int)
    lc = 0.6 * qo + 0.5 * acc + rng.normal(scale=1.2, size=N)
    th, lam = theta_lambda(m0, m1, lc, acc)
    ch = (x1 != x0).mean(); up = (x1 > x0).sum() / max((x1 != x0).sum(), 1)
    print(f"{name:52s} informes que cambian {ch:5.1%} (al alza {up:4.0%})   theta = {th:+.3f}   lambda = {lam:5.2f}")

print("\nEscenario simulado                                     cambios                        prueba a igual nota final / peso relativo")
scenario("1. Aprendizaje: el revisor corrige su propio error", "aprendizaje")
scenario("2. Mejora real del artículo durante la discusión", "mejora")
scenario("3. Persuasión: la nota sube sin información", "persuasion")
scenario("4. Mitad mejora real, mitad persuasión", "mezcla")
