"""API for the trained model.   python3 -m uvicorn backend.app:app --port 8765"""
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from backend.model import FEATURES, LIMITS, load

model, record = load()
app = FastAPI(title="Diabetes model", description="Logistic regression trained by Newton's method. Not medical advice.")


def limits(name):
    lo, hi = LIMITS[name]
    return {"ge": lo, "le": hi, "allow_inf_nan": False}


def measured(name):
    return Field(None, description="null or 0 = not measured", **limits(name))


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")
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
    return record


@app.post("/api/predict")
def predict(patient: Patient):
    row = [[getattr(patient, f) or 0 for f in FEATURES]]
    p = float(model.predict_proba(row)[0])
    return {"probability": p, "threshold": record["threshold"], "flagged": p >= record["threshold"],
            "intercept": float(model.coef[0]),
            "contributions": dict(zip(FEATURES, model.contributions(row)[0].tolist()))}
