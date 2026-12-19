"""All experiments for REPORT.md. Real Pima data only; no random numbers are used."""
import csv, itertools, time, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from logreg import *

# NumPy 2.0 on macOS raises false matmul warnings; finiteness is asserted below instead.
warnings.filterwarnings("ignore", message=".*encountered in matmul")
np.set_printoptions(precision=6, suppress=True, linewidth=130)
LOG = open("results.txt", "w")
def say(*a):
    print(*a); print(*a, file=LOG)
def head(t): say("\n=== " + t + " ===")

rows = [r for r in csv.reader(open("data/pima-indians-diabetes.csv")) if r]
raw = [r[:8] for r in rows]
R = np.array(raw, float); y = np.array([float(r[8]) for r in rows])
NAMES = ["pregnancies", "glucose", "blood pressure", "skin thickness", "insulin", "BMI", "pedigree", "age"]
mu, sd = R.mean(0), R.std(0); Z = (R - mu) / sd
n = len(y); X = np.c_[np.ones(n), Z]
norm = np.linalg.norm

head("A. Data"); say("n", n, "positives", int(y.sum()), "zeros per column", (R == 0).sum(0))
say("mean", mu); say("sd", sd)

head("B. Worked example: glucose only")
X1 = X[:, [0, 2]]; b = np.zeros(2)
say("sum z*y =", X1[:, 1] @ y, " X'X =", (X1.T @ X1).ravel())
for k in range(6):
    g, H = grad(b, X1, y), hess(b, X1); st = -np.linalg.solve(H, g)
    say(f"k={k} b=({b[0]:.8f},{b[1]:.8f}) loss={loss(b,X1,y):.6f} g=({g[0]:.6e},{g[1]:.6e}) "
        f"H=[{H[0,0]:.5f},{H[0,1]:.5f},{H[1,1]:.5f}] step=({st[0]:.6e},{st[1]:.6e})")
    b = b + st
for gl in (100, 148, 180): say("glucose", gl, "p =", float(sigmoid(np.array(b[0] + b[1] * (gl - mu[1]) / sd[1]))))
say("raw slope", b[1] / sd[1], "p=1/2 at glucose", mu[1] - b[0] / b[1] * sd[1])

head("C. Full model, lambda=0, stop at |g|<=1e-6|g0|")
bs = newton(X, y, rtol=1e-13, max_iter=12)[0]
def timed(f, reps=15):
    T = []
    for _ in range(reps):
        t = time.perf_counter(); out = f(); T.append(time.perf_counter() - t)
        if sum(T) > 1500e-3: break
    return out, 1e3 * np.median(T)
METH = {"Newton": lambda X, y, l: newton(X, y, l), "IRLS": lambda X, y, l: newton(X, y, l, kind="irls"),
        "Newton-FD": lambda X, y, l: newton(X, y, l, kind="fd"), "GD": lambda X, y, l: gradient_descent(X, y, l)}
for nm, f in METH.items():
    (b, k), ms = timed(lambda: f(X, y, 0.0)); assert np.isfinite(b).all()
    say(f"{nm:10s} iters={k:4d} ms={ms:8.3f} loss={loss(b,X,y):.6f} |b-b*|={norm(b-bs):.2e}")
se = np.sqrt(np.diag(np.linalg.inv(hess(bs, X))))
for nm, c, s in zip(["intercept"] + NAMES, bs, se):
    say(f"  {nm:15s} b={c:8.4f} se={s:.4f} z={c/s:6.2f} OR={np.exp(c):.3f} CI=({np.exp(c-1.96*s):.2f},{np.exp(c+1.96*s):.2f})")
PN = newton(X, y, rtol=1e-12, max_iter=8, path=True)[2]; eN = norm(PN - bs, axis=1)
say("Newton errors", " ".join(f"{e:.3e}" for e in eN)); say("e_{k+1}/e_k^2", " ".join(f"{eN[i+1]/eN[i]**2:.3f}" for i in range(4)))
PI = newton(X, y, rtol=1e-12, max_iter=8, path=True, kind="irls")[2]; q = min(len(PN), len(PI))
say("max Newton/IRLS iterate difference", f"{np.abs(PN[:q]-PI[:q]).max():.2e}")
PG = gradient_descent(X, y, rtol=1e-12, path=True)[2]; eG = norm(PG - bs, axis=1)
ev = np.linalg.eigvalsh(hess(bs, X)); L = np.linalg.eigvalsh(X.T @ X)[-1] / 4
say("eig H*", ev, "L", L, "cond H*", ev[-1] / ev[0])
say("GD predicted rate", 1 - ev[0] / L, "observed", (eG[130] / eG[100]) ** (1 / 30))

head("D. Finite-difference step h")
HS = 10.0 ** np.arange(-12, 1); Hs = hess(bs, X); eh = []
for h in HS:
    eh.append(norm(fd_hess(bs, X, y, h=h) - Hs) / norm(Hs)); say(f"h={h:.0e} rel err={eh[-1]:.2e}")

head("E. Features vs iterations and time, lambda=1, all 768 patients")
def poly(deg):
    P = np.array([Z[:, list(c)].prod(1) for q in range(1, deg + 1)
                  for c in itertools.combinations_with_replacement(range(8), q)]).T
    return np.c_[np.ones(n), (P - P.mean(0)) / P.std(0)]
scal = {m: [] for m in METH}; ds = []
for lab, A in [(f"first {k}", X[:, :k + 1]) for k in (1, 2, 4, 8)] + [(f"degree {q}", poly(q)) for q in (2, 3, 4)]:
    d = A.shape[1] - 1; ds.append(d); e = np.linalg.eigvalsh(A.T @ A); line = f"{lab:9s} d={d:3d} "
    ref = newton(A, y, 1.0, rtol=1e-11, max_iter=30)[0]; eh_ = np.linalg.eigvalsh(hess(ref, A, 1.0))
    line += f"L/lmin={(e[-1]/4+1)/eh_[0]:9.1f} "
    for nm, f in METH.items():
        (b, k), ms = timed(lambda: f(A, y, 1.0)); scal[nm].append((k, ms)); assert np.isfinite(b).all()
        line += f"| {nm} {k} it {ms:.2f} ms (gap {loss(b,A,y,1.0)-loss(ref,A,y,1.0):.0e}) "
    say(line)

head("F. Separability certificates (linear model, first m patients)")
from scipy.optimize import linprog
def lp(A, y):
    s = 2 * y - 1
    return {0: "separable", 2: "overlapping"}.get(linprog(np.zeros(A.shape[1]), A_ub=-s[:, None] * A,
            b_ub=-np.ones(len(y)), bounds=(None, None), method="highs").status, "LP failed")
bad = 0
for m in list(range(10, 101)) + [200, 400, 768]:
    v, c, k = certify(X[:m], y[:m]); ok = verify_exact(raw[:m], y[:m], v, c, mu, sd); l = lp(X[:m], y[:m])
    bad += (not ok) or l != v
    if m in (10, 15, 16, 17, 18, 19, 20, 30, 50, 100, 200, 400, 768): say(f"m={m:3d} {v:12s} steps={k} exact check={ok} LP={l}")
say("disagreements or failed proofs among 94 cases:", bad)
for q in (2, 3, 4):
    A = poly(q); v, c, k = certify(A, y); say(f"degree {q} d={A.shape[1]-1} all 768: {v} steps={k} patients in certificate={int((c>0).sum()) if v=='overlapping' else 'all margins>0'} residual of certificate={norm((2*y-1)*c@A) if v=='overlapping' else (  (2*y-1)*(A@c)).min():.1e} LP={lp(A,y)}")
v, c, k = certify(X[:18], y[:18]); say("alpha for m=18, scaled:", c / c.max())

head("G. Newton on 17 (separable) vs 18 (overlapping) patients")
def trace(m, K):
    A, t = X[:m], y[:m]; s = 2 * t - 1; b = np.zeros(9); out = []
    for k in range(K + 1):
        g = grad(b, A, t); st = wls_step(b, A, t); f = loss(b, A, t)
        out.append((f, norm(b), (s * (A @ b)).min(), -g @ st, np.linalg.eigvalsh(hess(b, A))[-1]))
        a = 1.0
        while loss(b + a * st, A, t) > f and a > 1e-10: a /= 2
        b = b + a * st
    return np.array(out)
T17, T18 = trace(17, 25), trace(18, 25)
for nm, T in (("m=17", T17), ("m=18", T18)):
    say(nm, " k      loss        loss ratio   |b|       min margin  decr^2/loss  lmax(H)")
    for k in list(range(0, 13)) + [15, 20, 25]:
        say(f"     {k:2d}  {T[k,0]:.4e}  {T[k,0]/T[k-1,0] if k else float('nan'):8.4f}  {T[k,1]:9.3f}  {T[k,2]:9.3f}  {T[k,3]/T[k,0]:.3e}  {T[k,4]:.2e}")
A, t = X[:17], y[:17]; eta = 4 / np.linalg.eigvalsh(A.T @ A)[-1]; b = np.zeros(9); GD17 = []
for k in range(1, 10**5 + 1):
    b = b - eta * grad(b, A, t)
    if k in (10, 100, 1000, 10**4, 10**5):
        GD17.append((k, loss(b, A, t), norm(b))); say(f"GD m=17 k={k} loss={GD17[-1][1]:.3e} |b|={norm(b):.3f} min margin={((2*t-1)*(A@b)).min():.3f}")
for lam in (1.0, 0.1, 0.01, 0.001):
    b, k = newton(A, t, lam); bg, kg = gradient_descent(A, t, lam); say(f"ridge m=17 lam={lam}: Newton {k} it, GD {kg} it, |b|={norm(b):.3f}, |b-bg|={norm(b-bg):.1e}")

head("H. Prediction: 10-fold CV, fold = row number mod 10 (no shuffling)")
def cv(R, y, lam=0.0):
    f = np.arange(len(y)) % 10; p = np.empty(len(y))
    for q in range(10):
        a = f != q; m, s = R[a].mean(0), R[a].std(0); D = np.c_[np.ones(len(y)), (R - m) / s]
        p[~a] = sigmoid(D[~a] @ newton(D[a], y[a], lam)[0])
    h = p > .5; P, N = p[y == 1], p[y == 0]
    auc = ((P[:, None] > N).mean() + .5 * (P[:, None] == N).mean())
    return f"acc={(h==y).mean():.4f} baseline={1-y.mean():.4f} sens={h[y==1].mean():.3f} spec={(~h[y==0]).mean():.3f} AUC={auc:.3f} TP={int(h[y==1].sum())} FN={int((~h[y==1]).sum())} FP={int(h[y==0].sum())} TN={int((~h[y==0]).sum())}"
say("all 768 as recorded:", cv(R, y))
cc = (R[:, 1:6] > 0).all(1); say("complete cases", int(cc.sum()), cv(R[cc], y[cc]))
Rc = R[cc]; Dc = np.c_[np.ones(cc.sum()), (Rc - Rc.mean(0)) / Rc.std(0)]
bc, k = newton(Dc, y[cc]); say("complete-case coefficients", bc, "iters", k)

# ---- figures ----
C = {"Newton": "#257de0", "GD": "#f47230", "Newton-FD": "#00b894"}; INK = "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e1e0d9", "grid.linewidth": .7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.edgecolor": "#c3c2b7", "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "axes.titlesize": 11, "axes.titlelocation": "left", "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False})
def save(f): plt.tight_layout(); plt.savefig(f, dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
ax[0].semilogy(np.maximum(eN[:7], 1e-16), "o-", c=C["Newton"], label="Newton / IRLS"); ax[0].semilogy(eG, c=C["GD"], label="Gradient descent")
ax[0].set(title="Distance to the solution, all 768 patients", xlabel="iteration", ylabel="‖β − β*‖"); ax[0].legend()
ax[1].loglog(HS, eh, "o-", c=C["Newton-FD"]); ax[1].set(title="Finite-difference Hessian: error against h", xlabel="h", ylabel="relative error")
save("fig_convergence.png")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for nm, lab, mk in (("Newton", "Newton", "o"), ("Newton-FD", "Newton, finite-difference H", "s"), ("GD", "Gradient descent", "^")):
    v = np.array(scal[nm], float)
    if nm != "Newton-FD": ax[0].loglog(ds, v[:, 0], mk + "-", c=C[nm], label=lab)
    ax[1].loglog(ds, v[:, 1], mk + "-", c=C[nm], label=lab)
ax[0].set(title="Iterations to converge (λ = 1)", xlabel="features built from the 8 measurements"); ax[1].set(title="Time to converge, ms (λ = 1)", xlabel="features built from the 8 measurements")
ax[0].legend(); ax[1].legend(); save("fig_scaling.png")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4)); kk = np.arange(26)
ax[0].semilogy(kk, T17[:, 0], "o-", c=C["Newton"], ms=5, label="17 patients (separable)"); ax[0].semilogy(kk, T18[:, 0], "s-", c=C["GD"], ms=5, label="18 patients (overlapping)")
ax[0].set(title="Newton's loss", xlabel="iteration"); ax[0].legend()
ax[1].plot(kk, T17[:, 1], "o-", c=C["Newton"], ms=5, label="17 patients (separable)"); ax[1].plot(kk, T18[:, 1], "s-", c=C["GD"], ms=5, label="18 patients (overlapping)")
ax[1].set(title="Size of the coefficients ‖β‖", xlabel="iteration"); ax[1].legend(); save("fig_separable.png")
LOG.close()
