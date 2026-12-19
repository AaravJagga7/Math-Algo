"""Float64 logistic objective. X includes a leading intercept."""

import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -np.asarray(z, float)))


class Objective:
    def __init__(self, X, y, lam=0., *, legacy=False):
        self.X, self.y = X, y = np.asarray(X, float), np.asarray(y, float)
        if (X.ndim != 2 or not X.size or y.shape != (len(X),)
                or not np.isfinite(X).all() or not np.isin(y, [0, 1]).all()
                or not np.isfinite(lam) or lam < 0):
            raise ValueError("invalid design, labels or penalty")
        self.n = 1 if legacy else len(X)
        self.pen = np.full(X.shape[1], float(lam))
        if not legacy:
            if not np.all(X[:, 0] == 1):
                raise ValueError("missing intercept")
            self.pen[0] = 0
        self.s = 2*y - 1
        self.count = dict(loss=0, gradient=0, hessian=0, wls=0)

    def loss(self, b):
        self.count["loss"] += 1
        return np.logaddexp(0., -self.s*(self.X @ b)).sum()/self.n + .5*(self.pen*b) @ b

    def grad(self, b):
        self.count["gradient"] += 1
        return -self.X.T @ (self.s*sigmoid(-self.s*(self.X @ b)))/self.n + self.pen*b

    def hess(self, b):
        self.count["hessian"] += 1
        z = self.X @ b
        return self.X.T @ ((sigmoid(z)*sigmoid(-z))[:, None]*self.X)/self.n + np.diag(self.pen)

    def fd(self, b, h=1e-5):
        if not np.isfinite(h) or h <= 0:
            raise ValueError("finite-difference step must be positive and finite")
        self.count["hessian"] += 1
        H = np.empty((len(b), len(b)))
        for j, step in enumerate(h*np.maximum(1., np.abs(b))):
            e = np.zeros(len(b))
            e[j] = step
            H[:, j] = (self.grad(b+e)-self.grad(b-e))/(2*step)
        return (H+H.T)/2, frobenius(H-H.T)

    def irls(self, b):
        self.count["wls"] += 1
        margin = self.s*(self.X @ b)
        r, q = sigmoid(-margin), sigmoid(margin)
        if np.min(r*q) < np.finfo(float).tiny:
            raise FloatingPointError("weight_underflow")
        ridge = np.sqrt(self.n*self.pen)
        A = np.vstack((np.sqrt(r*q)[:, None]*self.X, np.diag(ridge)))
        target = np.r_[self.s*np.sqrt(r/q), -ridge*b]
        step, _, rank, _ = np.linalg.lstsq(A, target, rcond=None)
        if rank < len(b):
            raise np.linalg.LinAlgError
        return step


def frobenius(matrix):
    """Scale before squaring so tiny nonzero curvature remains measurable."""
    scale = np.max(np.abs(matrix))
    return float(scale*np.linalg.norm(matrix/scale)) if scale else 0.


def curvature(obj, b, h=1e-5):
    b = np.asarray(b, float)
    H = obj.hess(b)
    D, skew = obj.fd(b, h)
    rank = int(np.linalg.matrix_rank(H))
    full = rank == len(b)
    norm = frobenius(H)
    condition = float(np.linalg.cond(H)) if full else None
    if full and not np.isfinite(condition):
        condition = None
    return dict(matrix=H.tolist(), spectrum=np.linalg.eigvalsh(H).tolist(), rank=rank,
                condition=condition, status="full rank" if full else "rank deficient",
                fd_asymmetry=skew, symmetry=frobenius(H-H.T),
                gradient=float(np.linalg.norm(obj.grad(b), np.inf)),
                fd_relative=frobenius(H-D)/norm if norm else None,
                fd_status="defined" if norm else "zero Hessian")


def slice_loss(obj, beta, axes=(0, 1)):
    grid = np.linspace(-1, 1, 21)
    basis = np.eye(len(beta))[list(axes)]
    return dict(axes=axes, reference=beta, offsets=grid.tolist(),
                loss=[[float(obj.loss(beta+x*basis[0]+y*basis[1])) for x in grid] for y in grid])
