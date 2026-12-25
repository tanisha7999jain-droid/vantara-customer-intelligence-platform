"""Machine learning training module for Vantara."""

from pathlib import Path
import logging

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    mean_absolute_error,
    r2_score
)

logging.basicConfig(level=logging.INFO)

DATA_PATH = Path("data/processed/customer_features.csv")
MODEL_DIR = Path("models_artifacts")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_features():
    """Load processed customer features."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Customer features not found. Run src/pipeline.py first."
        )

    return pd.read_csv(DATA_PATH)


def train_churn_models(df):
    """Train Logistic Regression and Random Forest models."""

    X = df.drop(columns=["CustomerID", "churn", "clv"], errors="ignore")
    y = df["churn"]

    if y.nunique() < 2:
        raise ValueError("Churn target must contain both classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            ))
        ]),

        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ))
        ])
    }

    results = {}

    for name, model in models.items():
        logging.info("Training %s...", name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        auc = roc_auc_score(y_test, probabilities)

        results[name] = {
            "accuracy": accuracy,
            "roc_auc": auc
        }

        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

        logging.info("%s accuracy: %.4f", name, accuracy)
        logging.info("%s ROC-AUC: %.4f", name, auc)
        logging.info(
            "\n%s",
            classification_report(y_test, predictions, zero_division=0)
        )

    return results


def train_clv_model(df):
    """Train a regression model using historical spending as a proxy."""

    X = df.drop(columns=["CustomerID", "churn", "clv"], errors="ignore")
    y = df["clv"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    joblib.dump(model, MODEL_DIR / "clv_random_forest.joblib")

    logging.info("CLV proxy MAE: %.4f", mae)
    logging.info("CLV proxy R2: %.4f", r2)

    return {"mae": mae, "r2": r2}


def main():
    """Run model training."""

    logging.info("Loading customer features...")
    df = load_features()

    logging.info("Training churn prediction models...")
    churn_results = train_churn_models(df)

    logging.info("Training CLV regression model...")
    clv_results = train_clv_model(df)

    logging.info("Training completed.")
    logging.info("Churn results: %s", churn_results)
    logging.info("CLV results: %s", clv_results)


if __name__ == "__main__":
    main()
