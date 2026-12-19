"""Team-operated timing reductions on successful measurements."""
import numpy as np


def summarize(samples):
    valid = [s for s in samples if s["status"]=="converged"]
    summary = dict(successes=len(valid), failures=len(samples)-len(valid))
    for field in ("seconds","per_step"):
        x = [s[field] for s in valid if s[field] is not None and s[field]>0]
        summary[field] = (dict(zip(("q1","median","q3"),np.percentile(x,[25,50,75]).tolist()))
                          if x else None)
    return summary


def scaling(cases, axis):
    fits = []
    for method in (r["method"] for r in cases[0]["runs"]):
        for field in ("seconds","per_step"):
            points = [(case[axis],run["timing"][field]["median"]) for case in cases
                      for run in case["runs"] if run["method"]==method and run["timing"][field]
                      and run["status"]=="converged"]
            slope = None
            if len({x for x,_ in points})>=5:
                x,y = np.log(points).T
                slope = float(np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0][0])
            fits.append(dict(method=method,metric=field,valid_sizes=len(points),slope=slope))
    return fits
