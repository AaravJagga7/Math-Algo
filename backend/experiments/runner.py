"""Local team entry point. No execution on API startup."""

import io
import json
import os
import platform
import tracemalloc
from datetime import datetime, timezone
from math import hypot
from hashlib import sha256
from tempfile import NamedTemporaryFile
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
from backend.engine import Objective, solve, sigmoid
from backend.experiments import eda, timing
from backend.experiments.inspection import checkpoints
from backend.evaluation import evaluation
from backend.feature_engineering import ABLATIONS, indices
from backend.pipeline import (SETS, NAMES, GRID, prepare, design, metrics, candidate, select,
                              curvature, slice_loss, explain)
from backend.train import HASH, SCHEMA, every_kth, load_data

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
IDS = [f"E{i:02}" for i in range(1, 13)]
METHODS = ["newton", "gd", "fd"]
SEED = 42
VERSION = 3
TIMED = set(IDS) - {"E08","E09","E11","E12"}
OBJECTIVE = "mean NLL + lambda/2 squared slopes"


class CompatibilityError(ValueError):
    """An intact result that cannot be used by this version of the application."""


def environment():
    config = io.StringIO()
    with redirect_stdout(config):
        np.show_config()
    return dict(python=platform.python_version(), numpy=np.__version__,
                machine=platform.platform(), cpu=platform.processor(), blas=config.getvalue(),
                threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                   "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                                                   "VECLIB_MAXIMUM_THREADS")})


def check_resume(data, repeats):
    if data["id"] not in TIMED:
        return
    expected = dict(environment(), repetitions=repeats)
    changes = []
    for key, current in expected.items():
        saved = data.get(key)
        if saved != current:
            changes.append("BLAS configuration" if key=="blas" else f"{key} ({saved!r} → {current!r})")
    if changes:
        raise CompatibilityError(f"{data['id']} timing configuration changed: " + ", ".join(changes))


def check_compatibility(data):
    if data.get("version") != VERSION:
        raise CompatibilityError("Incompatible artifact schema")
    if data.get("hash") != HASH:
        raise CompatibilityError("Stale artifact · dataset changed")
    if data.get("code") != fingerprint():
        raise CompatibilityError("Stale artifact · implementation changed")
    expected = dict(seed=SEED, objective=OBJECTIVE, tolerance=1e-6, cap=10000,
                    gradient_norm="infinity", armijo=1e-4, shrink=.5)
    changed = [key for key,value in expected.items() if data.get(key)!=value]
    if changed:
        raise CompatibilityError("Incompatible configuration · "+", ".join(changed))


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
            # Conflicting labels at the same point rule out strict separation.
            X[-1] = X[0]
            y[-1] = 1-y[0]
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
        length = hypot(*b)
        r.update(samples=samples, norm=length if np.isfinite(length) else None,
                 timing=timing.summarize(samples))
        if r["status"] != "nonfinite":
            r["curvature"] = curvature(obj, b, h)
            r["checkpoints"] = checkpoints(obj, r, h)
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
    if key == "EDA":
        return dict(development=eda.summarize(R,y), full=eda.summarize(raw,labels),
                    bins=12, association="pairwise observed", vif_method="median filled")
    folds = every_kth(y, 5)
    m = prepare(R, "M1")
    X = design(R, m)
    if key == "E08":
        result = select(R, y)
        model = result["model"]
        obj = Objective(design(R, model), y, model["lam"])
        result["fit"]["checkpoints"] = checkpoints(obj, result["fit"])
        result.update(curvature=curvature(obj, model["beta"]), landscape=slice_loss(obj, model["beta"]),
                      selection="Pooled five-fold log loss within 0.0001, then fewer terms, model ID, loss")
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
                    **evaluation(t,z,y.mean()),
                    calibration=[dict(bin=i, n=int(sum(bins == i)), positives=int(t[bins == i].sum()),
                                      probability_sum=float(sigmoid(z[bins == i]).sum())) for i in range(10)])
    if key in ("E09", "E11"):
        rows = []
        variants = [("M1","median")]
        if key == "E11":
            variants += [("M1","recorded"),("M1","mean")]+[(name,"median") for name in ABLATIONS]
        for name, imp in variants:
            for lam in (GRID if key == "E09" else [.01]):
                c = candidate(R, y, folds, name, lam, imp)
                prep = prepare(R, name, imp)
                o = Objective(design(R, prep), y, lam)
                r = solve(o, "damped", trace=False)
                row = dict(cv=c, fit=r, preprocessing=prep, norm=None, curvature=None, sensitivity=None)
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
    if any(c["name"] not in SETS or c["lam"] not in GRID or
           (c["status"]=="converged" and not isinstance(c["log_loss"],(int,float))) for c in search):
        raise ValueError("invalid search")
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
    validate_trace(fit,d)


def validate_trace(run, d):
    rows = run["trace"]
    if run["method"] not in METHODS+["damped","backtracking","irls"] or not isinstance(rows,list):
        raise ValueError("invalid optimizer")
    if not isinstance(run["counts"],dict) or not isinstance(run["status"],str):
        raise ValueError("missing status")
    if not rows and run["status"]!="nonfinite":
        raise ValueError("missing trace")
    if rows and (rows[-1]["beta"]!=run["beta"] or rows[-1]["loss"]!=run["final"]["loss"]):
        raise ValueError("inconsistent final iteration")
    for i,row in enumerate(rows):
        if (row["iteration"]!=i or len(row["beta"])!=d
                or not all(isinstance(row[k],(int,float)) for k in ("loss","gradient","seconds","alpha"))
                or not all(isinstance(x,(int,float)) for x in row["beta"])):
            raise ValueError("inconsistent trace")
    for point in run.get("checkpoints",[]):
        k = point["iteration"]
        if (k<0 or point["beta"]!=rows[k]["beta"] or point["loss"]!=rows[k]["loss"]
                or len(point["gradient"])!=d or np.shape(point["diagnostics"]["matrix"])!=(d,d)):
            raise ValueError("inconsistent checkpoint")


def read(key):
    if key not in IDS + ["EDA"]:
        raise ValueError("unknown experiment")
    path = ROOT / (key+".json")
    if path.is_symlink() or path.stat().st_size > 128*1024**2:
        raise ValueError("invalid artifact file")
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict) or data.get("id") != key or not data.get("result"):
        raise ValueError("artifact mismatch")
    json.dumps(data, allow_nan=False)
    check_compatibility(data)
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
        if (model["impute"] != "median" or min(model["scale"]) < 1e-100 or min(model["fill"]) <= 0
                or model["threshold"] != .5 or model["lam"] not in GRID
                or np.any(np.diff(model["bounds"], axis=0) < 0)):
            raise ValueError("invalid fitted preprocessing or configuration")
        if key == "E08":
            validate_selection(result, d+1)
        elif not isinstance(result["metrics"], dict) or not result["metrics"]:
            raise ValueError("missing evaluation")
        else:
            try:
                locked = read("E08")["result"]["model"]
            except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError) as exc:
                raise CompatibilityError("Incompatible E12 · current E08 required") from exc
            if locked != model:
                raise CompatibilityError("Incompatible E12 · model differs from E08")
            labels, logits = np.asarray(result["labels"]), np.asarray(result["logits"])
            if (labels.ndim!=1 or labels.shape!=logits.shape or not np.isin(labels,[0,1]).all()
                    or np.shape(result["probabilities"])!=labels.shape
                    or not np.allclose(sigmoid(logits),result["probabilities"])
                    or sum(b["n"] for b in result["calibration"])!=len(labels)):
                raise ValueError("inconsistent evaluation")
            for curve in ("roc","pr"):
                points = np.asarray(result[curve])
                if points.ndim!=2 or points.shape[1]!=2 or np.any((points<0)|(points>1)):
                    raise ValueError("invalid curve")
    elif key == "EDA":
        eda.validate(result)
    else:
        if not isinstance(result, list) or any(not isinstance(c, dict) for c in result):
            raise ValueError("invalid cases")
        if key in ("E03","E04"):
            for case in result:
                for run in case["runs"]:
                    if len(run["samples"])!=data["repetitions"] or timing.summarize(run["samples"])!=run["timing"]:
                        raise ValueError("inconsistent sample statistics")
            expected = timing.scaling(result, "d" if key=="E03" else "n")
            if not timing.matches(data.get("scaling"), expected):
                raise ValueError("inconsistent scaling fit")
        if key=="E09" and sorted(case["cv"]["lam"] for case in result)!=sorted(GRID):
            raise ValueError("missing or repeated regularization strength")
        if key=="E11":
            expected = [("M1","recorded"),("M1","mean"),("M1","median")]
            expected.extend((name,"median") for name in ABLATIONS)
            variants = [(case["cv"]["name"],case["cv"]["impute"]) for case in result]
            if sorted(variants)!=sorted(expected):
                raise ValueError("missing or repeated ablation variant")
        for case in result:
            if key in ("E09", "E11"):
                if "preprocessing" not in case:
                    raise ValueError("missing fitted feature definition")
                if key=="E09" and (case["cv"]["name"]!="M1" or case["cv"]["impute"]!="median"):
                    raise ValueError("regularization requires M1")
                if key=="E11" and case["cv"]["lam"]!=.01:
                    raise ValueError("ablation requires fixed penalty")
                prep = case["preprocessing"]
                names = [NAMES[j] for j in indices(prep["name"])]
                if (prep["name"]!=case["cv"]["name"] or prep["impute"]!=case["cv"]["impute"]
                        or names != prep["features"] or prep["features"] != case["cv"]["features"]
                        or len(case["fit"]["beta"]) != len(names)+1
                        or len(prep["mean"]) != len(names) or len(prep["scale"]) != len(names)
                        or min(prep["scale"]) <= 0):
                    raise ValueError("inconsistent experiment terms")
                if not case["cv"]["status"] or not case["fit"]["status"]:
                    raise ValueError("missing fit")
                if case["fit"]["status"]=="converged" and prep["beta"]!=case["fit"]["beta"]:
                    raise ValueError("coefficients differ from fitted preprocessing record")
            elif not case["runs"]:
                raise ValueError("missing trace")
            else:
                for run in case["runs"]:
                    validate_trace(run,case["d"]+1)
    return data


def fingerprint():
    base = Path(__file__).resolve().parents[2]
    digest = sha256()
    for folder in ("backend","scripts"):
        for path in sorted((base/folder).rglob("*.py")):
            digest.update(path.relative_to(base).as_posix().encode())
            digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def generate(key, repeats=10):
    if key not in IDS+["EDA"]:
        raise ValueError("unknown experiment")
    if (ROOT / (key+".json")).exists():
        raise FileExistsError("Archive existing run before regenerating")
    simulated = key in ("E03", "E04", "E05", "E06")
    timed = key in TIMED
    data = dict(id=key, hash=HASH, seed=SEED, source="Gaussian" if simulated else "Pima",
                schema=None if simulated else SCHEMA, version=VERSION, code=fingerprint(),
                created=datetime.now(timezone.utc).isoformat(),
                split=None if simulated else "file order stratified every fifth",
                objective=OBJECTIVE, repetitions=repeats if timed else None,
                armijo=1e-4, shrink=.5, gradient_norm="infinity",
                tolerance=1e-6, cap=10000, **environment(),
                result=run(key, repeats))
    if key in ("E03","E04"):
        data["scaling"] = timing.scaling(data["result"], "d" if key=="E03" else "n")
    payload = json.dumps(data, allow_nan=False, separators=(",",":")).encode()
    if len(payload)>128*1024**2:
        raise ValueError("artifact exceeds read limit")
    ROOT.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=ROOT, delete=False, suffix=".partial") as out:
        out.write(payload)
    tmp = Path(out.name)
    try:
        os.link(tmp, ROOT/(key+".json"))
    finally:
        tmp.unlink()
