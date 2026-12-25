"""Train baseline churn, CLV and customer segmentation models."""
from pathlib import Path
import json
import logging
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
DATA = Path("data/processed/customer_features.csv")
OUT = Path("models_artifacts")

def main():
    """Fit baseline models and persist artifacts plus evaluation metrics."""
    OUT.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        raise FileNotFoundError("Run `python -m src.pipeline` first to create customer_features.csv")
    df = pd.read_csv(DATA, index_col="CustomerID")
    target = df["churn"].astype(int)
    X = df.drop(columns=["churn", "clv"], errors="ignore").select_dtypes(include="number")
    X_train, X_test, y_train, y_test = train_test_split(
        X, target, test_size=0.2, random_state=42, stratify=target
    )
    models = {
        "logistic_regression": Pipeline([("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1500, class_weight="balanced"))]),
        "random_forest": Pipeline([("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=250, random_state=42,
                                             class_weight="balanced_subsample", min_samples_leaf=2))]),
    }
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, proba)) if y_test.nunique() > 1 else None,
        }
        joblib.dump({"model": model, "features": list(X.columns)}, OUT / f"{name}.joblib")
    # CLV is a historical spend proxy in this first iteration, not a guaranteed future-value estimate.
    clv_target = df["clv"].clip(lower=0)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, clv_target, test_size=0.2, random_state=42)
    clv_model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("model", HistGradientBoostingRegressor(random_state=42))])
    clv_model.fit(Xc_train, yc_train)
    clv_pred = clv_model.predict(Xc_test)
    metrics["clv_regression"] = {
        "mae": float(mean_absolute_error(yc_test, clv_pred)),
        "rmse": float(mean_squared_error(yc_test, clv_pred) ** 0.5),
        "r2": float(r2_score(yc_test, clv_pred)),
        "target_note": "Historical spend proxy; replace with forward-horizon CLV for production use."
    }
    joblib.dump({"model": clv_model, "features": list(X.columns)}, OUT / "clv_model.joblib")
    # Clustering uses standardized numeric customer features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.fillna(0))
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_scaled)
    gmm = GaussianMixture(n_components=4, random_state=42).fit(X_scaled)
    joblib.dump({"scaler": scaler, "model": kmeans, "features": list(X.columns)}, OUT / "kmeans.joblib")
    joblib.dump({"scaler": scaler, "model": gmm, "features": list(X.columns)}, OUT / "gmm.joblib")
    metrics["dataset"] = {"customers": int(len(df)), "churn_rate": float(target.mean())}
    (OUT / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    logging.info("Training complete. Metrics saved to %s/model_metrics.json", OUT)

if __name__ == "__main__":
    main()
