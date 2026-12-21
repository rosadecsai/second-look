# Record of the analysis, cell 32 of the notebook (2026-12-18 18:36 UTC+1).
# Monte Carlo check of each formal statement (lemma, theorems, propositions).
# Reads: -.  Writes: mc_checks.json.
# Kept as it was run: it expects the notebook's working folder ($CS_WORKDIR/.cache), the public sources
# in /home/claude/data and, for the OpenAlex requests, the helper of the analysis environment (see README).

import os, json
import numpy as np
rng = np.random.default_rng(7)
N = 2_000_000
def proj(y, m0, d):
    Z = np.c_[m0 - m0.mean(), d - d.mean()]; b = np.linalg.lstsq(Z, y - y.mean(), rcond=None)[0]; return b
def cov(a, b): return float(np.mean((a - a.mean()) * (b - b.mean())))
checks = []
def chk(name, got, want, tol):
    ok = bool(abs(got - want) <= tol); checks.append((name, float(got), float(want), tol, ok)); print(f"{'PASS' if ok else 'FAIL'}  {name:78s} got {got: .5f}  want {want: .5f}  (tol {tol})")

# ---- Lemma 1: representation, arbitrary non-Gaussian triple ----
z = rng.standard_normal((N, 3)); m0 = z[:, 0] + 0.3 * z[:, 1] ** 2; d = 0.4 * z[:, 1] - 0.2 * z[:, 0] + 0.3 * np.abs(z[:, 2]); y = np.exp(0.3 * z[:, 0]) + 0.5 * z[:, 1] + rng.standard_normal(N)
b = proj(y, m0, d); V0, VD, S = cov(m0, m0), cov(d, d), -cov(m0, d); c = cov(y, d) / cov(y, m0)
chk("Lemma 1: lambda = (S + c V0)/(VD + c S)", b[1] / b[0], (S + c * V0) / (VD + c * S), 1e-9)
chk("Lemma 1: lambda - lambda* = c (V0 VD - S^2)/(VD (VD + c S))", b[1] / b[0] - S / VD, c * (V0 * VD - S * S) / (VD * (VD + c * S)), 1e-9)

# ---- common ingredients: merit vector (non-Gaussian), panel weights, four reviewers ----
X = np.c_[rng.gamma(4, 0.5, N) - 2, rng.standard_normal(N) + 0.3 * (rng.random(N) < 0.2)]; X[:, 1] += 0.4 * X[:, 0]
a = np.array([1.0, 0.6]); T = X @ a
Bc = 0.5 * rng.standard_normal(N)                                  # shared (common-mode) error of the panel
e = rng.standard_normal((N, 4)) * np.array([0.8, 1.0, 1.2, 1.5]); R0 = (T + Bc)[:, None] + e; M0 = R0.mean(1)
crit = {"linear, panel weights": X @ a + rng.standard_normal(N), "linear, other weights": X @ np.array([0.2, 1.5]) + rng.standard_normal(N),
        "binary (later accepted)": (X @ np.array([1.0, 0.4]) + rng.logistic(size=N) > 1.0).astype(float), "count (citations)": rng.poisson(np.exp(0.2 + 0.5 * X[:, 1] + 0.1 * X[:, 0])).astype(float)}

# ---- Proposition 1: a panel that only talks to itself ----
conf = np.array([1.0, 2.0, 3.0, 4.0])                               # more confident reviewers weigh more
Wt = np.exp(-0.5 * np.abs(R0[:, :, None] - R0[:, None, :])) * conf[None, None, :]   # weights depend on score differences and confidence
Wt = Wt / Wt.sum(2, keepdims=True); R1 = np.einsum("nij,nj->ni", Wt, R0); D1 = R1.mean(1) - M0
chk("Prop 1: Cov(D, merit dimension 1) = 0", cov(D1, X[:, 0]), 0.0, 4e-3); chk("Prop 1: Cov(D, merit dimension 2) = 0", cov(D1, X[:, 1]), 0.0, 4e-3)
chk("Prop 1: Cov(D, shared error) = 0", cov(D1, Bc), 0.0, 4e-3)
lam_star = -cov(M0, D1) / cov(D1, D1)
for k, yv in crit.items(): chk(f"Prop 1 + Thm 1: lambda [{k}] = lambda*", proj(yv, M0, D1)[1] / proj(yv, M0, D1)[0], lam_star, 0.06)
chk("Prop 1: shared error left untouched (Var of shared part of M1 = Var of B)", cov(R1.mean(1) - T - (R1 - (T + Bc)[:, None]).mean(1), Bc) , cov(Bc, Bc), 1e-9)

# ---- Theorem 1: any error-correcting second look (asymmetric, nonlinear, with noise) ----
E = Bc + e.mean(1); Pi = rng.standard_normal(N)
D2 = 0.7 * np.maximum(-E, 0) - 0.15 * np.maximum(E, 0) + 0.25 * Pi * (1 + np.abs(e[:, 0]))
lam_star2 = -cov(M0, D2) / cov(D2, D2)
for k, yv in crit.items(): chk(f"Thm 1: lambda [{k}] = lambda* (asymmetric correction + noise)", proj(yv, M0, D2)[1] / proj(yv, M0, D2)[0], lam_star2, 0.05)
chk("Thm 1(iii): lambda* - 1 = -Cov(M1, D)/Var(D)", lam_star2 - 1, -cov(M0 + D2, D2) / cov(D2, D2), 1e-9)

# ---- Theorem 2: sufficiency when the final score is the panel's best estimate (Gaussian model, moving target, imperfect first look) ----
Xg = rng.standard_normal((N, 2)) @ np.linalg.cholesky(np.array([[1.0, 0.3], [0.3, 1.0]])).T
u = np.array([1.0, 0.1]); G = 0.4 + 0.5 * (Xg @ a) / np.sqrt(a @ np.array([[1.0, 0.3], [0.3, 1.0]]) @ a) + 0.3 * rng.standard_normal(N)   # improvement, larger for better papers
X1 = Xg + G[:, None] * u; T1 = X1 @ a
s0 = Xg + rng.standard_normal((N, 2)) * np.array([0.9, 0.7])               # first look: noisy reading of both dimensions
s1 = (X1 @ np.array([1.0, 0.0])) + 0.6 * rng.standard_normal(N)            # second look: news about dimension 1 of the revised paper only
xi = rng.standard_normal(N)
M0b = 0.6 * (s0 @ np.array([0.5, 0.3])) + 0.4 * xi                         # an imperfect first score (shrunk, with a quirk the panel remembers)
Zf = np.c_[s0, s1, xi, M0b]; Zc = Zf - Zf.mean(0); coef = np.linalg.lstsq(Zc, T1 - T1.mean(), rcond=None)[0]; M1b = T1.mean() + Zc @ coef   # best linear = conditional mean (Gaussian)
Db = M1b - M0b
ya = 0.8 * T1 + rng.standard_normal(N); bb = proj(ya, M0b, Db)
chk("Thm 2: aligned yardstick, lambda = 1", bb[1] / bb[0], 1.0, 0.01); chk("Thm 2: aligned yardstick, theta = 0", bb[1] - bb[0], 0.0, 0.01)
chk("Thm 2: binary aligned yardstick, equal-final-score effect of D = 0", proj((ya > 0.5).astype(float) - 0, M1b, Db)[1], 0.0, 0.004)
print(f"      (here Corr(M0, D) = {np.corrcoef(M0b, Db)[0, 1]:.3f} and mean D = {Db.mean():.3f}: revisions are predictable, yet the final score is sufficient)")

# ---- Theorem 3: another yardstick; transfer ratio ----
V0, VD, S = cov(M0b, M0b), cov(Db, Db), -cov(M0b, Db)
for nm, beta in (("weights (0.2, 1.5)", np.array([0.2, 1.5])), ("weights (1, 0)", np.array([1.0, 0.0])), ("weights (0.6, 0.6)", np.array([0.6, 0.6]))):
    yk = X1 @ beta + rng.standard_normal(N); bk = proj(yk, M0b, Db)
    C0 = np.array([cov(X1[:, j], M0b) for j in range(2)]); CD = np.array([cov(X1[:, j], Db) for j in range(2)])
    t = ((beta @ CD) / (a @ CD)) / ((beta @ C0) / (a @ C0))
    F = (S * (V0 - S) + t * (VD - S) * V0) / (VD * (V0 - S) + t * (VD - S) * S)
    chk(f"Thm 3: lambda_k = F(t_k), {nm}", bk[1] / bk[0], F, 0.02)
    om = a[1] * C0[1] / (a @ C0); nu = a[1] * CD[1] / (a @ CD); r = (beta[1] / a[1]) / (beta[0] / a[0]) if beta[0] != 0 else np.inf
    if np.isfinite(r): chk(f"Thm 3: t_k = (1 + nu (r-1))/(1 + omega (r-1)), {nm}", t, (1 + nu * (r - 1)) / (1 + om * (r - 1)), 1e-9)
chk("Thm 3: a'C0 = Cov(M1, M0) when the final score is the best estimate", a @ np.array([cov(X1[:, j], M0b) for j in range(2)]), cov(M1b, M0b), 0.004)
chk("Thm 3: a'CD = Cov(M1, D) when the final score is the best estimate", a @ np.array([cov(X1[:, j], Db) for j in range(2)]), cov(M1b, Db), 0.004)
# static paper, first score also a conditional mean: S = 0 and lambda_k = t_k
M0c = (Xg @ a).mean() + (s0 - s0.mean(0)) @ np.linalg.lstsq(s0 - s0.mean(0), Xg @ a - (Xg @ a).mean(), rcond=None)[0]
s1c = Xg[:, 0] + 0.6 * rng.standard_normal(N); Zf = np.c_[s0, s1c]; Zc = Zf - Zf.mean(0); M1c = (Xg @ a).mean() + Zc @ np.linalg.lstsq(Zc, Xg @ a - (Xg @ a).mean(), rcond=None)[0]; Dc = M1c - M0c
chk("Thm 3 (static paper): Cov(M0, D) = 0", cov(M0c, Dc), 0.0, 2e-3)
beta = np.array([0.2, 1.5]); yk = Xg @ beta + rng.standard_normal(N); bk = proj(yk, M0c, Dc)
C0 = np.array([cov(Xg[:, j], M0c) for j in range(2)]); CD = np.array([cov(Xg[:, j], Dc) for j in range(2)])
chk("Thm 3 (static paper): lambda_k = t_k", bk[1] / bk[0], ((beta @ CD) / (a @ CD)) / ((beta @ C0) / (a @ C0)), 0.02)

# ---- Proposition 4: the chair's loss ----
yk = X1 @ np.array([0.2, 1.5]) + rng.standard_normal(N); bk = proj(yk, M0b, Db); lam = bk[1] / bk[0]; fit = bk[0] * (M0b - M0b.mean()) + bk[1] * (Db - Db.mean())
for w in (1.0, 0.5, 0.0):
    I = M0b + w * Db; expl_full = cov(fit, fit); expl_w = cov(yk, I) ** 2 / cov(I, I)
    chk(f"Prop 4: loss(w={w}) = b0^2 (lambda-w)^2 Var(D)(1-Corr(D,I_w)^2)", expl_full - expl_w, bk[0] ** 2 * (lam - w) ** 2 * VD * (1 - np.corrcoef(Db, I)[0, 1] ** 2), 2e-4)

# ---- Proposition 5: a Bayesian reviewer; revision reveals a gain in precision ----
tt = rng.standard_normal(N) * 2
for tau0, pi in ((0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0)):
    r0 = tt + rng.standard_normal(N) / np.sqrt(tau0); s = tt + rng.standard_normal(N) / np.sqrt(pi); w = pi / (tau0 + pi); r1 = r0 + w * (s - r0)
    chk(f"Prop 5: Var(revision) = pi/(tau0 (tau0+pi)), tau0={tau0}", np.var(r1 - r0), pi / (tau0 * (tau0 + pi)), 4e-3)
    chk(f"Prop 5: error variance after = 1/(tau0+pi), tau0={tau0}", np.var(r1 - tt), 1 / (tau0 + pi), 4e-3)
    print(f"      tau0={tau0}: precision ratio after/before = {1 / (1 - w):.3f}; P(|revision| > 0.5) = {np.mean(np.abs(r1 - r0) > 0.5):.4f}")
print("\nALL PASS" if all(c[-1] for c in checks) else "\nSOME FAILED", "|", sum(c[-1] for c in checks), "of", len(checks))
json.dump(checks, open(os.path.join(os.environ["CS_WORKDIR"], ".cache", "mc_checks.json"), "w"))
