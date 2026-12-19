"""Logistic regression solvers and a separability certificate. Derivations: REPORT.md.

loss  l(b) = sum log(1+exp(x_i'b)) - y_i x_i'b  + lam/2 |b|^2
grad  g = X'(p-y) + lam b          Hessian  H = X'WX + lam I,  W = diag(p(1-p))
(For simplicity the ridge term also covers the intercept.)
"""
from fractions import Fraction
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))          # no overflow for any z


def loss(b, X, y, lam=0.0):
    s = 2 * y - 1                                   # labels as -1/+1
    return np.logaddexp(0.0, -s * (X @ b)).sum() + 0.5 * lam * (b @ b)


def grad(b, X, y, lam=0.0):
    s = 2 * y - 1
    r = sigmoid(-s * (X @ b))                       # r_i = |p_i - y_i|, accurate when tiny
    return -X.T @ (s * r) + lam * b


def hess(b, X, lam=0.0):
    z = X @ b
    w = sigmoid(z) * sigmoid(-z)
    return X.T @ (w[:, None] * X) + lam * np.eye(X.shape[1])


def fd_hess(b, X, y, lam=0.0, h=1e-5):
    """Central differences of the gradient: 2d gradient evaluations."""
    H = np.empty((len(b), len(b)))
    for j in range(len(b)):
        e = np.zeros(len(b)); e[j] = h
        H[:, j] = (grad(b + e, X, y, lam) - grad(b - e, X, y, lam)) / (2 * h)
    return (H + H.T) / 2


def wls_step(b, X, y, lam=0.0):
    """The margin-request form of IRLS: regress the requests s_i/(1-r_i) on X
    with weights r_i(1-r_i). Solved by least squares; H is never formed."""
    s = 2 * y - 1
    m = s * (X @ b)
    r, q = sigmoid(-m), sigmoid(m)                  # q = 1-r
    A, t = np.sqrt(r * q)[:, None] * X, s * np.sqrt(r / q)
    if lam > 0:
        A = np.vstack([A, np.sqrt(lam) * np.eye(len(b))])
        t = np.r_[t, -np.sqrt(lam) * b]
    return np.linalg.lstsq(A, t, rcond=None)[0]


def newton(X, y, lam=0.0, rtol=1e-6, max_iter=100, kind="exact", path=False):
    """kind: 'exact' | 'irls' | 'fd'. Stops when |g| <= rtol*|g(0)|."""
    b = np.zeros(X.shape[1]); g = grad(b, X, y, lam); stop = rtol * np.linalg.norm(g)
    P = [b]; k = 0
    while np.linalg.norm(g) > stop and k < max_iter:
        if kind == "irls":
            step = wls_step(b, X, y, lam)
        else:
            H = hess(b, X, lam) if kind == "exact" else fd_hess(b, X, y, lam)
            step = -np.linalg.solve(H, g)
        t, f, slope = 1.0, loss(b, X, y, lam), g @ step
        while loss(b + t * step, X, y, lam) > f + 1e-4 * t * slope + 1e-12 * abs(f) and t > 1e-10:
            t /= 2                                  # backtracking safeguard
        b = b + t * step; g = grad(b, X, y, lam); k += 1
        if path: P.append(b)
    return (b, k, np.array(P)) if path else (b, k)


def gradient_descent(X, y, lam=0.0, rtol=1e-6, max_iter=10**6, path=False):
    """Fixed step 1/L with L = lambda_max(X'X)/4 + lam."""
    eta = 1 / (np.linalg.eigvalsh(X.T @ X)[-1] / 4 + lam)
    b = np.zeros(X.shape[1]); g = grad(b, X, y, lam); stop = rtol * np.linalg.norm(g)
    P = [b]; k = 0
    while np.linalg.norm(g) > stop and k < max_iter:
        b = b - eta * g; g = grad(b, X, y, lam); k += 1
        if path: P.append(b)
    return (b, k, np.array(P)) if path else (b, k)


def certify(X, y, max_iter=60):
    """Run Newton until it PROVES one of two mutually exclusive facts:
      ('separable', b)     every margin s_i x_i'b > 0
      ('overlapping', a)   a >= 0, a != 0 and sum a_i s_i x_i = 0  (so no separator exists)
    Returns (verdict, certificate, Newton steps used)."""
    s = 2 * y - 1; S = s[:, None] * X; b = np.zeros(X.shape[1])
    Q = np.linalg.qr(S)[0]
    for k in range(max_iter + 1):
        m = S @ b
        if m.min() > 0: return "separable", b, k
        r = sigmoid(-m); a = r - Q @ (Q.T @ r)
        if a.min() > 1e-9: return "overlapping", a, k
        K = r > 1e-6                                # fallback: patients that still "ask"
        if K.sum() > X.shape[1]:                    # an overlapping subset is enough
            q = np.linalg.qr(S[K])[0]; aK = r[K] - q @ (q.T @ r[K])
            if aK.min() > 1e-9:
                a = np.zeros(len(y)); a[K] = aK
                return "overlapping", a, k
        step, t, f = wls_step(b, X, y), 1.0, loss(b, X, y)
        while loss(b + t * step, X, y) > f and t > 1e-10: t /= 2
        b = b + t * step
    return "undecided", None, max_iter


def _solve_exact(A, c):
    n = len(c); M = [row[:] + [v] for row, v in zip(A, c)]
    for i in range(n):
        p = next(j for j in range(i, n) if M[j][i] != 0); M[i], M[p] = M[p], M[i]
        M[i] = [v / M[i][i] for v in M[i]]
        for j in range(n):
            if j != i and M[j][i] != 0:
                f = M[j][i]; M[j] = [u - f * v for u, v in zip(M[j], M[i])]
    return [row[-1] for row in M]


def verify_exact(raw_rows, y, verdict, cert, mu, sd):
    """Re-check a certificate in exact rational arithmetic on the decimals in the CSV.
    raw_rows: lists of strings. Returns True only if the proof holds exactly."""
    S = [[(1 if yi else -1) * v for v in [Fraction(1)] + [Fraction(c) for c in row]]
         for row, yi in zip(raw_rows, y)]
    if verdict == "separable":                       # move b to raw units, test signs
        c = np.r_[cert[0] - (cert[1:] * mu / sd).sum(), cert[1:] / sd]
        c = [Fraction(float(v)) for v in c]
        return all(sum(u * v for u, v in zip(row, c)) > 0 for row in S)
    a = [Fraction(float(v)) for v in cert]; d = len(S[0])
    G = [[sum(row[i] * row[j] for row in S) for j in range(d)] for i in range(d)]
    c = _solve_exact(G, [sum(ai * row[i] for ai, row in zip(a, S)) for i in range(d)])
    a = [ai - sum(u * v for u, v in zip(row, c)) for ai, row in zip(a, S)]
    zero = all(sum(ai * row[i] for ai, row in zip(a, S)) == 0 for i in range(d))
    return zero and min(a) > 0   # strict: also proves the minimiser exists
