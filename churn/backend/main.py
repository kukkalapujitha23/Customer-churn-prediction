"""FastAPI service:  uvicorn backend.main:app --reload"""
import json
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ml.explain import ChurnExplainer
from ml.features import SERVICES, add_features as _features

ROOT = Path(__file__).resolve().parents[1]
bundle = joblib.load(ROOT / "models" / "churn.joblib")
pipeline, threshold = bundle["pipeline"], bundle["threshold"]
explainer = ChurnExplainer(pipeline, bundle["background"])

YesNo = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(..., ge=0, le=100)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(..., ge=0, le=1000)
    TotalCharges: Optional[float] = Field(None, ge=0)


def to_row(c: Customer) -> dict:
    row = c.model_dump()
    if row["TotalCharges"] is None:
        row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
    # Keep dependent fields consistent with the training data.
    if row["PhoneService"] == "No":
        row["MultipleLines"] = "No phone service"
    elif row["MultipleLines"] == "No phone service":
        row["MultipleLines"] = "No"
    for s in SERVICES:
        if row["InternetService"] == "No":
            row[s] = "No internet service"
        elif row[s] == "No internet service":
            row[s] = "No"
    return row


def risk_level(p: float) -> str:
    if p >= max(0.6, threshold):
        return "High"
    return "Medium" if p >= threshold else "Low"


app = FastAPI(title="Churn Prediction API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def read_report(name):
    return json.loads((ROOT / "reports" / name).read_text())


@app.get("/health")
def health():
    return {"status": "ok", "model": bundle["model_name"]}


@app.get("/metrics")
def metrics():
    return read_report("metrics.json")


@app.get("/eda")
def eda():
    return read_report("eda.json")


@app.post("/predict")
def predict(customer: Customer):
    row = to_row(customer)
    frame = pd.DataFrame([row])
    p = float(pipeline.predict_proba(_features(frame))[0, 1])
    values = explainer.values(frame)[0]
    top = sorted(zip(explainer.names, values.tolist()), key=lambda t: -abs(t[1]))[:8]
    return {"probability": p, "will_churn": p >= threshold, "threshold": threshold,
            "risk": risk_level(p),
            "explanation": [{"feature": n, "impact": v} for n, v in top]}


@app.post("/predict/batch")
def predict_batch(customers: List[Customer]):
    if not customers:
        return []
    frame = pd.DataFrame([to_row(c) for c in customers])
    probs = pipeline.predict_proba(_features(frame))[:, 1]
    return [{"probability": float(p), "will_churn": bool(p >= threshold),
             "risk": risk_level(p)} for p in probs]


