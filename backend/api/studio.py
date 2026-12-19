"""Read-only Curvance endpoints. Legacy /api/model and /api/predict remain available."""
from math import hypot
from fastapi import APIRouter, HTTPException
from backend.model import FEATURES, LIMITS, CAN_BE_MISSING
from backend.experiments.runner import IDS, read
from backend.train import HASH, SCHEMA, load_data

router = APIRouter(prefix="/api")
UNITS = ["count", "mg/dL", "mmHg", "mm", "µU/mL", "kg/m²", "index", "years"]


def artifact(key):
    try:
        return read(key)
    except FileNotFoundError:
        raise HTTPException(404, "Not run")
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


@router.get("/experiments")
@router.get("/artifacts")
def index():
    states = {}
    for key in IDS + ["EDA"]:
        try:
            result = artifact(key)["result"]
            states[key] = "Available"
            if key != "EDA" and isinstance(result, list):
                for case in result:
                    for run in case.get("runs", []) + [case.get("fit", {}), case.get("cv", {})]:
                        if (run.get("failure") or run.get("status", "converged") != "converged"
                                or any(s["status"] != "converged" for s in run.get("samples", []))):
                            states[key] = "Contains failures"
            if key == "E08" and any(c["status"] != "converged" for c in result["search"]):
                states[key] = "Contains failures"
        except HTTPException as exc:
            states[key] = exc.detail
        except (AttributeError, KeyError, TypeError):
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
    model = training()["model"]
    result = artifact("E12")["result"]
    if model != result["model"]:
        raise HTTPException(409, "E12 uses a different model from E08")
    return result["metrics"]


@router.get("/views/{key}")
def view(key: str):
    """Reduce large research files before crossing the wire."""
    data = detail(key)
    result = data["result"]
    if key=="E12":
        if training()["model"] != result["model"]:
            raise HTTPException(409, "E12 uses a different model from E08")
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
                                 if k not in ("matrix","spectrum")}
            compact["runs"].append(item)
        cases.append(compact)
    return dict(cases=cases, scaling=data.get("scaling",[]))
