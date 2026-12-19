"""Logistic regression with ridge penalty, trained by Newton's method (REPORT.md).

Minimises  sum log(1+exp(x_i'b)) - y_i x_i'b  +  lam/2 * |b without intercept|^2.
"""
import json
import warnings
from pathlib import Path

import numpy as np

from logreg import sigmoid

# NumPy 2.0 on macOS raises false matmul warnings; fit() asserts finiteness instead.
warnings.filterwarnings("ignore", message=".*encountered in matmul")

FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "pedigree", "age"]
# In the dataset a 0 in these columns means "not measured".
CAN_BE_MISSING = [1, 2, 3, 4, 5]
# Accepted input, lowest and highest. The dataset has no one under 21.
LIMITS = {"pregnancies": (0, 25), "glucose": (0, 600), "blood_pressure": (0, 250), "skin_thickness": (0, 120),
          "insulin": (0, 1500), "bmi": (0, 100), "pedigree": (0, 5), "age": (21, 120)}
PREPROCESSING = ["as_recorded", "median", "median_and_flags"]
MODEL_PATH = Path(__file__).with_name("model.json")


def fit_newton(X, y, lam, tol=1e-10, max_iter=50):
    """Returns (coefficients, Newton steps). The intercept, column 0, is not penalised."""
    pen = np.full(X.shape[1], float(lam))
    pen[0] = 0.0
    b = np.zeros(X.shape[1])

    def loss(b):
        z = X @ b
        return (np.logaddexp(0.0, z) - y * z).sum() + 0.5 * pen @ b**2

    def grad(b):
        return X.T @ (sigmoid(X @ b) - y) + pen * b

    g = grad(b)
    stop = tol * np.linalg.norm(g)
    for k in range(max_iter + 1):
        if np.linalg.norm(g) <= stop:
            return b, k
        z = X @ b
        H = X.T @ ((sigmoid(z) * sigmoid(-z))[:, None] * X) + np.diag(pen)
        step = -np.linalg.solve(H, g)
        t, f = 1.0, loss(b)
        while loss(b + t * step) > f + 1e-4 * t * (g @ step) + 1e-12 * abs(f) and t > 1e-10:
            t /= 2
        b = b + t * step
        g = grad(b)
        assert np.isfinite(b).all() and np.isfinite(g).all()
    raise RuntimeError("Newton's method did not converge")


class DiabetesModel:
    """Preprocessing and coefficients together. Everything is learned from the rows given to fit()."""

    def __init__(self, preprocessing="median", lam=1.0):
        assert preprocessing in PREPROCESSING
        self.preprocessing, self.lam = preprocessing, lam

    def _columns(self, R):
        """Raw measurements (0 or NaN = missing) -> unscaled model columns."""
        R = np.array(R, float)
        M = R[:, CAN_BE_MISSING]
        missing = np.isnan(M) | (M == 0)
        R[:, CAN_BE_MISSING] = np.where(missing, self.fill, M)
        return np.c_[R, missing] if self.preprocessing == "median_and_flags" else R

    def fit(self, R, y):
        R = np.asarray(R, float)
        M = R[:, CAN_BE_MISSING]
        if self.preprocessing == "as_recorded":
            self.fill = np.zeros(len(CAN_BE_MISSING))
        else:
            self.fill = np.nanmedian(np.where(M == 0, np.nan, M), axis=0)
        A = self._columns(R)
        self.mean, self.sd = A.mean(0), A.std(0)
        self.sd[self.sd == 0] = 1.0
        X = np.c_[np.ones(len(A)), (A - self.mean) / self.sd]
        self.coef, self.steps = fit_newton(X, np.asarray(y, float), self.lam)
        return self

    def contributions(self, R):
        """How much each of the 8 measurements adds to the log-odds, one row per patient."""
        C = self.coef[1:] * (self._columns(R) - self.mean) / self.sd
        out = C[:, :8].copy()
        if C.shape[1] > 8:                       # a "missing" flag belongs to its measurement
            out[:, CAN_BE_MISSING] += C[:, 8:]
        return out

    def predict_proba(self, R):
        return sigmoid(self.coef[0] + self.contributions(R).sum(1))

    def to_dict(self):
        return {"preprocessing": self.preprocessing, "lam": self.lam, "newton_steps": self.steps,
                "fill": self.fill.tolist(), "mean": self.mean.tolist(), "sd": self.sd.tolist(),
                "coef": self.coef.tolist()}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["preprocessing"], d["lam"])
        m.steps = d["newton_steps"]
        for k in ("fill", "mean", "sd", "coef"):
            setattr(m, k, np.array(d[k]))
        return m


def load(path=MODEL_PATH):
    """Returns (model, full saved record including threshold and test results)."""
    record = json.loads(Path(path).read_text())
    return DiabetesModel.from_dict(record["model"]), record
