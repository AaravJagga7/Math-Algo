"""API for the trained model.   python3 -m uvicorn backend.app:app --port 8765"""
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.model import FEATURES, LIMITS, load

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from backend.api.studio import router, artifact
from backend.pipeline import explain

try:
    model, record = load()
except (OSError, ValueError, KeyError, TypeError):
    model, record = None, None
app = FastAPI(title="Curvance", description="Logistic regression trained by Newton's method. Not medical advice.")


def limits(name):
    lo, hi = LIMITS[name]
    return {"ge": lo, "le": hi, "allow_inf_nan": False}


def measured(name):
    return Field(None, description="null or 0 = not measured", **limits(name))


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    pregnancies: int = Field(ge=LIMITS["pregnancies"][0], le=LIMITS["pregnancies"][1])
    glucose: Optional[float] = measured("glucose")
    blood_pressure: Optional[float] = measured("blood_pressure")
    skin_thickness: Optional[float] = measured("skin_thickness")
    insulin: Optional[float] = measured("insulin")
    bmi: Optional[float] = measured("bmi")
    pedigree: float = Field(**limits("pedigree"))
    age: float = Field(**limits("age"))


@app.get("/api/model")
def describe():
    """How the model was trained and how it did on the test patients."""
    if model is None:
        raise HTTPException(503, "Legacy model unavailable")
    return record


@app.post("/api/predict")
def predict(patient: Patient):
    if model is None:
        raise HTTPException(503, "Legacy model unavailable")
    row = [[getattr(patient, f) or 0 for f in FEATURES]]
    p = float(model.predict_proba(row)[0])
    return {"probability": p, "threshold": record["threshold"], "flagged": p >= record["threshold"],
            "intercept": float(model.coef[0]),
            "contributions": dict(zip(FEATURES, model.contributions(row)[0].tolist()))}

app.include_router(router)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    return JSONResponse(status_code=422, content={"detail": "Check field names, numeric values and ranges"})


class Term(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    feature: str
    group: str
    transformed: float
    center: float
    scale: float
    value: float
    coefficient: float
    contribution: float


class Explanation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, protected_namespaces=())
    version: int
    model_id: str
    input_order: list[str]
    original: list[int | float | None]
    imputation: str
    measurements: dict[str, float]
    imputed: dict[str, str]
    imputed_values: dict[str, float]
    outside: list[str]
    terms: list[Term]
    intercept: float
    logit: float
    probability: float = Field(ge=0, le=1)
    threshold: float
    classification: int
    sensitivity: dict[str, float | None]
    contrasts: dict[str, dict[str, float]]


@app.post("/api/studio/predict", response_model=Explanation)
@app.post("/api/sensitivity", response_model=Explanation)
def studio_prediction(patient: Patient):
    model_data = artifact("E08")["result"]["model"]
    return explain([getattr(patient, f) for f in FEATURES], model_data)
