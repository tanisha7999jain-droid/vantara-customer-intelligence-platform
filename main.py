"""FastAPI service for customer churn and CLV predictions."""
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Vantara Customer Intelligence API", version="1.0.0")
ARTIFACTS = Path("models_artifacts")

class CustomerFeatures(BaseModel):
    recency: float = Field(ge=0)
    frequency: float = Field(ge=0)
    monetary: float = Field(ge=0)
    avg_order_value: float = Field(ge=0)
    total_items: float = Field(ge=0)
    unique_products: float = Field(ge=0)
    active_days: float = Field(ge=0)
    return_rate: float = Field(ge=0, le=1)
    avg_basket_size: float = Field(ge=0)
    engagement_score: float = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "service": "Vantara Customer Intelligence API"}

@app.get("/metadata")
def metadata():
    return {"project": "Vantara Customer Intelligence Platform",
            "available_artifacts": [p.name for p in ARTIFACTS.glob("*.joblib")] if ARTIFACTS.exists() else []}

@app.post("/predict")
def predict(customer: CustomerFeatures):
    artifact_path = ARTIFACTS / "random_forest.joblib"
    if not artifact_path.exists():
        raise HTTPException(status_code=503, detail="Model not trained. Run python -m src.pipeline and python -m src.train.")
    artifact = joblib.load(artifact_path)
    row = pd.DataFrame([customer.model_dump()]).reindex(columns=artifact["features"], fill_value=0)
    probability = float(artifact["model"].predict_proba(row)[0, 1])
    return {"churn_probability": probability,
            "risk_level": "High" if probability >= 0.7 else "Medium" if probability >= 0.4 else "Low"}

@app.post("/predict/clv")
def predict_clv(customer: CustomerFeatures):
    path = ARTIFACTS / "clv_model.joblib"
    if not path.exists():
        raise HTTPException(status_code=503, detail="CLV model not trained.")
    artifact = joblib.load(path)
    row = pd.DataFrame([customer.model_dump()]).reindex(columns=artifact["features"], fill_value=0)
    return {"estimated_historical_value_proxy": max(0.0, float(artifact["model"].predict(row)[0]))}
