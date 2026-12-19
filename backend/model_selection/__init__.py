import numpy as np
from backend.engine import Objective, solve
from backend.train import every_kth
from backend.feature_engineering import NAMES, SETS, indices
from backend.preprocessing import design, prepare
from backend.evaluation import metrics

GRID = [0., .0001, .001, .01, .1, 1.]


def candidate(R, y, folds, name, lam, impute="median"):
    folds = np.asarray(folds)
    if folds.shape != (len(y),) or not np.array_equal(np.unique(folds), np.arange(5)):
        raise ValueError("every row must belong to one of five nonempty folds")
    z = np.empty(len(y))
    features = [NAMES[i] for i in indices(name)]
    info = dict(name=name, lam=lam, size=len(features), parameters=len(features)+1,
                features=features, impute=impute)
    conditions = []
    for fold in range(5):
        train = folds != fold
        m = prepare(R[train], name, impute)
        objective = Objective(design(R[train], m), y[train], lam)
        r = solve(objective, "damped", trace=False)
        if r["status"] != "converged":
            return dict(info, status=r["status"], fold=fold)
        H = objective.hess(np.asarray(r["beta"]))
        condition = np.linalg.cond(H) if np.linalg.matrix_rank(H)==len(H) else np.inf
        conditions.append(float(condition) if np.isfinite(condition) else None)
        z[~train] = design(R[~train], m) @ r["beta"]
    return dict(info, status="converged", fold_conditions=conditions,
                median_condition=float(np.median(conditions)) if None not in conditions else None,
                **metrics(y, z))


def select(R, y):
    folds = every_kth(y, 5)
    search = [candidate(R, y, folds, n, l) for n in SETS for l in GRID if n != "M5" or l]
    valid = [c for c in search if c["status"] == "converged"]
    if not valid:
        raise RuntimeError("all candidates failed")
    floor = min(c["log_loss"] for c in valid)
    best = min((c for c in valid if c["log_loss"] <= floor+.0001),
               key=lambda c: (c["size"], c["name"], c["log_loss"]))
    m = prepare(R, best["name"])
    obj = Objective(design(R, m), y, best["lam"])
    fit = solve(obj, "damped")
    if fit["status"] != "converged":
        raise RuntimeError(fit["status"])
    m.update(beta=fit["beta"], lam=best["lam"], threshold=.5)
    return dict(model=m, search=search, fit=fit)
