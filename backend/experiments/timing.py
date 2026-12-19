"""Team-operated timing reductions on successful measurements."""
import numpy as np


def summarize(samples):
    valid = [s for s in samples if s["status"]=="converged"]
    summary = dict(successes=len(valid), failures=len(samples)-len(valid))
    for field in ("seconds","per_step"):
        x = [s[field] for s in valid if s[field] is not None and np.isfinite(s[field]) and s[field]>0]
        summary[field] = None
        if x:
            q1, median, q3 = np.percentile(x,[25,50,75]).tolist()
            summary[field] = dict(count=len(x), q1=q1, median=median, q3=q3)
    return summary


def scaling(cases, axis):
    fits = []
    for method in (r["method"] for r in cases[0]["runs"]):
        for field in ("seconds","per_step"):
            points = []
            measurements = failures = 0
            for case in cases:
                run = next((r for r in case["runs"] if r["method"]==method),None)
                if run is None:
                    continue
                failures += run["timing"]["failures"]
                stats = run["timing"][field]
                if (run["status"]!="converged" or run.get("failure") or not stats
                        or not np.isfinite(stats["median"]) or stats["median"]<=0 or case[axis]<=0):
                    continue
                points.append((case[axis],stats["median"]))
                measurements += stats["count"]
            sizes = len({x for x,_ in points})
            fit = dict(method=method, metric=field, valid_sizes=sizes, measurements=measurements,
                       failed_samples=failures, slope=None, intercept=None, r_squared=None,
                       status="insufficient measurements")
            if sizes>=5:
                x,y = np.log10(points).T
                slope, intercept = np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
                residual = y-(intercept+slope*x)
                total = np.sum((y-y.mean())**2)
                fit.update(status="fitted", slope=float(slope), intercept=float(intercept),
                           r_squared=float(1-residual@residual/total) if np.ptp(y)>0 else None)
            fits.append(fit)
    return fits


def matches(saved, expected):
    """Allow roundoff in least squares across BLAS builds, never in sample counts."""
    if not isinstance(saved, list) or len(saved) != len(expected):
        return False
    for record, reference in zip(saved, expected):
        if not isinstance(record, dict) or record.keys() != reference.keys():
            return False
        for key, value in reference.items():
            actual = record[key]
            if isinstance(value, float):
                if type(actual) not in (int, float) or not np.isclose(value, actual, rtol=1e-10, atol=1e-12):
                    return False
            elif actual != value:
                return False
    return True
