"""Local team entry point. No execution on API startup."""

import io
import json
import os
import platform
import tracemalloc
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
from backend.engine import Objective, solve, sigmoid
from backend.pipeline import (SETS, NAMES, GRID, prepare, design, metrics, candidate, select,
                              curvature, slice_loss, explain)
from backend.train import HASH, SCHEMA, every_kth, load_data

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
IDS = [f"E{i:02}" for i in range(1, 13)]
METHODS = ["newton", "gd", "fd"]
SEED = 42


def synthetic(n, d, mode="ordinary", rho=0.):
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(n, d))
    if rho:
        X[:, -1] = rho*X[:, 0] + np.sqrt(1-rho*rho)*X[:, -1]
    z = X @ (rng.normal(size=d)/np.sqrt(d))
    if mode == "ordinary":
        y = rng.binomial(1, sigmoid(z))
    else:
        y = (z > 0).astype(int)
        if mode == "near":
            y[np.argmin(abs(z))] ^= 1
    return np.c_[np.ones(n), X], y


def benchmark(X, y, lam, methods, repeats, *, h=1e-5, rate=1., start=None, validation=None):
    obj = Objective(X, y, lam)
    runs = []
    for method in methods:
        options = dict(h=h, rate=rate, start=start)
        solve(obj, method, cap=2, trace=False, **options)
        samples = []
        for _ in range(repeats):
            r = solve(obj, method, trace=False, **options)
            k = r["final"]["iteration"] if r["final"] else 0
            samples.append(dict(status=r["status"], seconds=r["seconds"], iterations=k,
                                per_step=r["seconds"]/k if k else None, counts=r["counts"]))
        tracemalloc.start()
        try:
            solve(obj, method, cap=1, trace=False, **options)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        r = solve(obj, method, **options)
        r["traced_step_peak_bytes"] = peak
        b = np.array(r["beta"])
        r.update(samples=samples, norm=float(np.linalg.norm(b)))
        if r["status"] != "nonfinite":
            r["curvature"] = curvature(obj, b, h)
            if validation is not None and r["status"] == "converged":
                V, labels = validation
                r["validation"] = metrics(labels, V @ b)
        runs.append(r)
    return dict(n=len(X), d=X.shape[1]-1, lam=lam, h=h, rate=rate, runs=runs,
                start="zero" if start is None else start.tolist())


def run(key, repeats):
    raw, labels = load_data()
    test = every_kth(labels, 5) == 4
    R, y = raw[~test], labels[~test]
    folds = every_kth(y, 5)
    m = prepare(R, "M1")
    X = design(R, m)
    if key == "E08":
        result = select(R, y)
        model = result["model"]
        obj = Objective(design(R, model), y, model["lam"])
        result.update(curvature=curvature(obj, model["beta"]), landscape=slice_loss(obj, model["beta"]))
        return result
    if key == "E12":
        locked = read("E08")
        model = locked["result"]["model"]
        z = design(raw[test], model) @ model["beta"]
        t = labels[test]
        rng = np.random.default_rng(SEED)
        bootstrap = []
        for _ in range(500):
            ix = rng.integers(len(t), size=len(t))
            bootstrap.append(metrics(t[ix], z[ix]) if len(np.unique(t[ix])) == 2 else None)
        bins = np.minimum((10*sigmoid(z)).astype(int), 9)
        return dict(model=model, metrics=metrics(t, z), bootstrap=bootstrap,
                    calibration=[dict(bin=i, n=int(sum(bins == i)), positives=int(t[bins == i].sum()),
                                      probability_sum=float(sigmoid(z[bins == i]).sum())) for i in range(10)])
    if key in ("E09", "E11"):
        rows = []
        for imp in (["median", "mean"] if key == "E11" else ["median"]):
            for lam in (GRID if key == "E09" else [.01]):
                c = candidate(R, y, folds, "M1", lam, imp)
                prep = prepare(R, "M1", imp)
                o = Objective(design(R, prep), y, lam)
                r = solve(o, "damped", trace=False)
                row = dict(cv=c, fit=r, norm=None, curvature=None, sensitivity=None)
                if r["status"] == "converged":
                    prep["beta"] = r["beta"]
                    row.update(norm=float(np.linalg.norm(r["beta"])),
                               curvature=curvature(o, r["beta"]),
                               sensitivity=explain(np.median(R, axis=0), prep)["sensitivity"])
                rows.append(row)
        return rows
    if key in ("E01", "E02"):
        keep = folds != 0
        prep = prepare(R[keep], "M1")
        methods = METHODS if key == "E01" else METHODS+["damped", "backtracking", "irls"]
        case = benchmark(design(R[keep], prep), y[keep], .01, methods, repeats,
                         validation=(design(R[~keep], prep), y[~keep]))
        return [dict(case, preprocessing=prep, validation_fold=0)]
    if key in ("E03", "E04"):
        sizes = ([(2000, d) for d in (8, 16, 32, 64, 128, 256)] if key == "E03"
                 else [(n, 16) for n in (100, 250, 500, 1000, 2000, 4000)])
        return [benchmark(*synthetic(n, d), .01, METHODS, repeats) for n, d in sizes]
    if key == "E05":
        cases = []
        for mode in ("perfect", "near"):
            A, t = synthetic(500, 8, mode)
            for lam in (0., .01):
                case = benchmark(A, t, lam, METHODS, repeats)
                for r in case["runs"]:
                    r["strict_separator"] = bool(np.all((2*t-1)*(A @ r["beta"]) > 0))
                    if r["strict_separator"] and lam == 0:
                        r["failure"] = "no finite unregularized minimizer"
                cases.append(dict(case, mode=mode))
        return cases
    if key == "E06":
        return [dict(benchmark(*synthetic(500, 8, rho=rho), 0., METHODS, repeats), rho=rho)
                for rho in (.9, .99, .99999, 1.)]
    if key == "E07":
        return [benchmark(X, y, .01, ["fd"], repeats, h=10.**-k) for k in range(2, 9)]
    if key == "E10":
        return [benchmark(X, y, .01, METHODS, repeats, rate=rate, start=start)
                for start in (None, np.random.default_rng(SEED).normal(size=9)) for rate in (.1, 1., 10.)]
    raise ValueError(key)


def validate_selection(result, d):
    fit = result["fit"]
    if (fit["status"] != "converged" or fit["beta"] != result["model"]["beta"]
            or not isinstance(fit["trace"], list) or not fit["trace"]
            or fit["trace"][-1]["beta"] != fit["beta"]
            or not isinstance(fit["counts"], dict) or not isinstance(fit["final"], dict)):
        raise ValueError("invalid final fit")
    search = result["search"]
    if not isinstance(search, list) or not search or not any(
            c["status"] == "converged" and c["name"] == result["model"]["name"]
            and c["lam"] == result["model"]["lam"] for c in search):
        raise ValueError("selected candidate missing")
    curvature_data = result["curvature"]
    landscape = result["landscape"]
    n = len(landscape["offsets"])
    if not 1 <= n <= 101 or landscape["reference"] != fit["beta"]:
        raise ValueError("invalid loss slice")
    for values, shape in ((curvature_data["matrix"], (d, d)),
                          (curvature_data["spectrum"], (d,)),
                          (landscape["loss"], (n, n))):
        a = np.asarray(values)
        if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError("invalid diagnostics")


def read(key):
    if key not in IDS + ["EDA"]:
        raise ValueError("unknown experiment")
    path = ROOT / (key+".json")
    if path.is_symlink() or path.stat().st_size > 128*1024**2:
        raise ValueError("invalid artifact file")
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict) or data.get("id") != key or data.get("hash") != HASH or not data.get("result"):
        raise ValueError("artifact mismatch")
    json.dumps(data, allow_nan=False)
    result = data["result"]
    if key in ("E08", "E12"):
        model = result["model"]
        names = [NAMES[i] for i in SETS[model["name"]]]
        d = len(names)
        if model["features"] != names:
            raise ValueError("feature order mismatch")
        for field, shape in (("beta", (d+1,)), ("mean", (d,)), ("scale", (d,)),
                             ("fill", (5,)), ("bounds", (2, 8))):
            a = np.asarray(model[field])
            if (a.shape != shape or a.dtype.kind not in "fiu"
                    or not np.isfinite(a).all() or np.max(abs(a.astype(float))) > 1e100):
                raise ValueError("invalid fitted values")
        if (min(model["scale"]) < 1e-100 or min(model["fill"]) <= 0
                or model["threshold"] != .5 or model["lam"] not in GRID
                or np.any(np.diff(model["bounds"], axis=0) < 0)):
            raise ValueError("invalid fitted preprocessing or configuration")
        if key == "E08":
            validate_selection(result, d+1)
        elif not isinstance(result["metrics"], dict) or not result["metrics"]:
            raise ValueError("missing evaluation")
    elif key != "EDA":
        if not isinstance(result, list) or any(not isinstance(c, dict) for c in result):
            raise ValueError("invalid cases")
        for case in result:
            if key in ("E09", "E11"):
                if not case["cv"]["status"] or not case["fit"]["status"]:
                    raise ValueError("missing fit")
            elif not case["runs"] or any(not r["status"] or not isinstance(r["trace"], list)
                                         for r in case["runs"]):
                raise ValueError("missing trace")
    return data


def generate(key, repeats=10):
    if (ROOT / (key+".json")).exists():
        raise FileExistsError("Archive existing run before regenerating")
    config = io.StringIO()
    with redirect_stdout(config):
        np.show_config()
    simulated = key in ("E03", "E04", "E05", "E06")
    timed = key not in ("E08", "E09", "E11", "E12")
    data = dict(id=key, hash=HASH, seed=SEED, source="Gaussian" if simulated else "Pima",
                schema=None if simulated else SCHEMA,
                split=None if simulated else "file order stratified every fifth",
                objective="mean NLL + lambda/2 squared slopes", repetitions=repeats if timed else None,
                armijo=1e-4, shrink=.5, gradient_norm="infinity",
                tolerance=1e-6, cap=10000, python=platform.python_version(), numpy=np.__version__,
                machine=platform.platform(), cpu=platform.processor(), blas=config.getvalue(),
                threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                result=run(key, repeats))
    payload = json.dumps(data, allow_nan=False)
    ROOT.mkdir(exist_ok=True)
    with (ROOT / (key+".json")).open("x", encoding="utf8") as out:
        out.write(payload)
