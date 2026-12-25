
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


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

DATA_PATH = Path("data/processed/customer_features.csv")
MODEL_DIR = Path("models_artifacts")

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_features():
    """Load processed customer features."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Customer features not found. "
            "Run python -m src.pipeline first."
        )

    df = pd.read_csv(DATA_PATH)

    if "CustomerID" not in df.columns:
        raise ValueError("CustomerID column is missing.")

    if df.empty:
        raise ValueError("Customer feature dataset is empty.")

    return df


def train_churn_models(df):
    """Train Logistic Regression and Random Forest models."""

    if "churn" not in df.columns:
        raise ValueError("Churn target column is missing.")

    X = df.drop(
        columns=["CustomerID", "churn", "clv"],
        errors="ignore"
    )

    y = df["churn"].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "Churn target must contain both classes."
        )

    if len(df) < 10:
        raise ValueError(
            "Not enough customers for reliable model training."
        )

    X = X.replace([float("inf"), float("-inf")], pd.NA)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    if y_test.nunique() < 2:
        raise ValueError(
            "Test data must contain both churn classes."
        )

    models = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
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

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        auc = roc_auc_score(
            y_test,
            probabilities
        )

        results[name] = {
            "accuracy": float(accuracy),
            "roc_auc": float(auc)
        }

        model_path = MODEL_DIR / f"{name}.joblib"

        joblib.dump(model, model_path)

        logging.info(
            "%s accuracy: %.4f",
            name,
            accuracy
        )

        logging.info(
            "%s ROC-AUC: %.4f",
            name,
            auc
        )

        logging.info(
            "\n%s",
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        logging.info(
            "Model saved to %s",
            model_path
        )

    return results


def train_clv_model(df):
    """
    Train a model to estimate historical spending.

    This is a historical spending proxy, not true future CLV.
    """

    if "clv" not in df.columns:
        raise ValueError("CLV target column is missing.")

    # Remove features directly derived from the target.
    # This reduces direct target leakage.
    excluded_columns = [
        "CustomerID",
        "churn",
        "clv",
        "Monetary",
        "AverageOrderValue",
        "AverageMonthlySpend",
        "TotalQuantity"
    ]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    y = pd.to_numeric(
        df["clv"],
        errors="coerce"
    )

    X = X.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    valid_rows = y.notna() & (y >= 0)

    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    if len(X) < 10:
        raise ValueError(
            "Not enough customers to train the spending model."
        )

    if y.nunique() < 2:
        raise ValueError(
            "Historical spending target must contain variation."
        )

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

    logging.info("Training historical spending model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    model_path = MODEL_DIR / "clv_random_forest.joblib"

    joblib.dump(model, model_path)

    logging.info(
        "Historical spending proxy MAE: %.4f",
        mae
    )

    logging.info(
        "Historical spending proxy R2: %.4f",
        r2
    )

    logging.info(
        "Spending model saved to %s",
        model_path
    )

    return {
        "mae": float(mae),
        "r2": float(r2)
    }


def main():
    """Run model training."""

    logging.info("Loading customer features...")

    df = load_features()

    logging.info(
        "Loaded %s customer records.",
        len(df)
    )

    logging.info("Training churn prediction models...")

    churn_results = train_churn_models(df)

    logging.info("Training historical spending model...")

    clv_results = train_clv_model(df)

    logging.info("Training completed.")

    logging.info(
        "Churn results: %s",
        churn_results
    )

    logging.info(
        "Historical spending results: %s",
        clv_results
    )


if __name__ == "__main__":
    main()

