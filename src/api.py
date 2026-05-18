"""FastAPI prediction endpoint for ChurnShield."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent.parent / "models" / "best_model.pkl"

app = FastAPI(
    title="ChurnShield API",
    description="Predict customer churn probability using a trained ML model.",
    version="0.1.0",
)


def _load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. "
            "Run `python src/train.py` first to train and save the model."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


_model = None


def get_model():
    global _model
    if _model is None:
        _model = _load_model()
    return _model


class CustomerFeatures(BaseModel):
    senior_citizen: int = Field(..., ge=0, le=1, example=0)
    partner: Literal["Yes", "No"] = "No"
    tenure_months: int = Field(..., ge=1, le=72, example=12)
    monthly_charges: float = Field(..., ge=0, le=200, example=65.5)
    total_charges: float | None = Field(None, example=786.0)
    num_support_calls: int = Field(..., ge=0, le=20, example=2)
    contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    payment_method: Literal[
        "Electronic check", "Mailed check", "Bank transfer", "Credit card"
    ] = "Electronic check"
    internet_service: Literal["DSL", "Fiber optic", "No"] = "DSL"
    tech_support: Literal["Yes", "No", "No internet service"] = "No"
    streaming_tv: Literal["Yes", "No", "No internet service"] = "No"


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool
    risk_level: Literal["Low", "Medium", "High"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    try:
        model = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    import sys; sys.path.insert(0, str(Path(__file__).parent))
    from features import add_derived_features

    df = pd.DataFrame([customer.model_dump()])
    df = add_derived_features(df)

    prob = float(model.predict_proba(df)[:, 1][0])
    churn = prob >= 0.5
    risk = "High" if prob >= 0.7 else ("Medium" if prob >= 0.4 else "Low")

    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=churn,
        risk_level=risk,
    )


@app.post("/predict/batch")
def predict_batch(customers: list[CustomerFeatures]):
    if len(customers) > 1000:
        raise HTTPException(status_code=400, detail="Batch size limit is 1000")

    try:
        model = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    import sys; sys.path.insert(0, str(Path(__file__).parent))
    from features import add_derived_features

    df = pd.DataFrame([c.model_dump() for c in customers])
    df = add_derived_features(df)

    probs = model.predict_proba(df)[:, 1]
    return [
        {
            "index": i,
            "churn_probability": round(float(p), 4),
            "churn_prediction": bool(p >= 0.5),
            "risk_level": "High" if p >= 0.7 else ("Medium" if p >= 0.4 else "Low"),
        }
        for i, p in enumerate(probs)
    ]
