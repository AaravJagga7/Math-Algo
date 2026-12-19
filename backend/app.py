"""API for the trained model.   python3 -m uvicorn backend.app:app --port 8765"""
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from backend.model import FEATURES, load

model, record = load()
app = FastAPI(title="Diabetes model", description="Logistic regression trained by Newton's method. Not medical advice.")


def measured(limit):
    return Field(None, ge=0, le=limit, allow_inf_nan=False, description="null or 0 = not measured")


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pregnancies: int = Field(ge=0, le=25)
    glucose: Optional[float] = measured(600)
    blood_pressure: Optional[float] = measured(250)
    skin_thickness: Optional[float] = measured(120)
    insulin: Optional[float] = measured(1500)
    bmi: Optional[float] = measured(100)
    pedigree: float = Field(ge=0, le=5, allow_inf_nan=False)
    age: float = Field(ge=21, le=120, allow_inf_nan=False, description="the dataset has no one under 21")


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
