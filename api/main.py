"""FastAPI backend for Vantara Customer Intelligence Platform."""

from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Vantara Customer Intelligence API",
    description="Customer churn prediction and CLV estimation API",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models_artifacts"


class CustomerData(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Customer features required by the trained model"
    )


def load_model(model_name):
    """Load a trained model from the artifacts folder."""

    model_path = MODEL_DIR / model_name

    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Model not found. Please train the models first."
        )

    try:
        return joblib.load(model_path)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to load the trained model."
        )


def prepare_input(model, features):
    """Prepare customer features in the correct model column order."""

    expected_columns = list(model.feature_names_in_)

    missing_columns = [
        column for column in expected_columns
        if column not in features
    ]

    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Some required customer features are missing.",
                "missing_features": missing_columns
            }
        )

    return pd.DataFrame(
        [[features[column] for column in expected_columns]],
        columns=expected_columns
    )


@app.get("/")
def home():
    return {
        "message": "Welcome to Vantara Customer Intelligence Platform",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "Vantara API"
    }


@app.post("/predict/churn")
def predict_churn(customer: CustomerData):
    """Predict whether a customer is likely to churn."""

    model = load_model("random_forest.joblib")
    input_data = prepare_input(model, customer.features)

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    return {
        "churn_prediction": prediction,
        "churn_status": (
            "Likely to Churn" if prediction == 1
            else "Likely to Stay"
        ),
        "churn_probability": round(probability, 4)
    }


@app.post("/predict/clv")
def predict_clv(customer: CustomerData):
    """Estimate customer value using the trained regression model."""

    model = load_model("clv_random_forest.joblib")
    input_data = prepare_input(model, customer.features)

    prediction = float(model.predict(input_data)[0])

    return {
        "estimated_clv_proxy": round(prediction, 2),
        "note": (
            "This is a historical spending-based proxy, "
            "not a true future customer lifetime value."
        )
    }
