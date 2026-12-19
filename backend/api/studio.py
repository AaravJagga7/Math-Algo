"""Read-only Curvance endpoints. Legacy /api/model and /api/predict remain available."""
from math import hypot
from fastapi import APIRouter, HTTPException
from backend.model import FEATURES, LIMITS, CAN_BE_MISSING
from backend.experiments.runner import IDS, read, CompatibilityError
from backend.train import HASH, SCHEMA, load_data

router = APIRouter(prefix="/api")
UNITS = ["count", "mg/dL", "mmHg", "mm", "µU/mL", "kg/m²", "index", "years"]


def artifact(key):
    try:
        return read(key)
    except FileNotFoundError:
        raise HTTPException(404, "Not run")
    except CompatibilityError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, KeyError, IndexError, TypeError, OSError, OverflowError, RecursionError):
        raise HTTPException(409, "Invalid artifact")


@router.get("/health")
def health():
    R, _ = load_data()
    try:
        artifact("E08")
        state = "Available"
    except HTTPException as exc:
        state = exc.detail
    return dict(status="ready", model_ready=state=="Available", model_status=state,
                hash=HASH, rows=len(R), target=SCHEMA[-1],
                schema=[dict(key=f, name=SCHEMA[i], unit=UNITS[i], limits=LIMITS[f],
                             optional=i in CAN_BE_MISSING,
                             missing=int(sum(R[:, i] == 0)) if i in CAN_BE_MISSING else 0)
                        for i, f in enumerate(FEATURES)])


def has_failures(key, result):
    """A scientific outcome, not a software error: some run did not converge."""
    if key == "E08":
        return any(c["status"] != "converged" for c in result["search"])
    if key == "EDA" or not isinstance(result, list):
        return False
    for case in result:
        for run in case.get("runs", []) + [case.get("fit", {}), case.get("cv", {})]:
            if (run.get("failure") or run.get("status", "converged") != "converged"
                    or any(s["status"] != "converged" for s in run.get("samples", []))):
                return True
    return False


@router.get("/experiments")
@router.get("/artifacts")
def index():
    """Per-experiment readiness. One unreadable file never hides the others."""
    states = {}
    for key in IDS + ["EDA"]:
        try:
            result = artifact(key)["result"]
            states[key] = "Contains failures" if has_failures(key, result) else "Available"
        except HTTPException as exc:
            states[key] = exc.detail
        except Exception:
            states[key] = "Invalid artifact"
    return states


@router.get("/artifacts/{key}")
def detail(key: str):
    if key not in IDS + ["EDA"]:
        raise HTTPException(404, "Unknown experiment")
    return artifact(key)


@router.get("/training")
def training():
    return artifact("E08")["result"]


@router.get("/configuration/{key}")
def configuration(key: str):
    """Read saved provenance without transferring potentially large traces."""
    if key not in IDS:
        raise HTTPException(404, "Unknown experiment")
    data = artifact(key)
    return {k: value for k, value in data.items() if k != "result"}


@router.get("/evaluation")
def evaluation():
    return artifact("E12")["result"]["metrics"]


@router.get("/views/{key}")
def view(key: str):
    """Reduce large research files before crossing the wire."""
    data = detail(key)
    result = data["result"]
    if key=="E12":
        return {k:v for k,v in result.items() if k not in
                ("model","probabilities","labels","logits","bootstrap")}
    if key in ("EDA","E08","E09","E11"):
        return result
    cases = []
    for case in result:
        compact = dict(case, runs=[])
        for run in case["runs"]:
            item = {k:v for k,v in run.items() if k not in
                    ("beta","samples","curvature","checkpoints","trace")}
            item["initial_loss"] = run["trace"][0]["loss"] if run["trace"] else None
            if key in ("E01","E02"):
                item.update(trace=run["trace"], checkpoints=run.get("checkpoints",[]))
            elif key=="E05":
                rows = run["trace"]
                stride = max(1, len(rows)//400)
                item["trajectory"] = [
                    dict(iteration=t["iteration"], loss=t["loss"],
                         norm=hypot(*t["beta"]))
                    for i,t in enumerate(rows) if i%stride==0 or i==len(rows)-1]
            item["curvature"] = {k:v for k,v in run.get("curvature",{}).items()
                                 if k != "matrix"}
            compact["runs"].append(item)
        cases.append(compact)
    return dict(cases=cases, scaling=data.get("scaling",[]))
