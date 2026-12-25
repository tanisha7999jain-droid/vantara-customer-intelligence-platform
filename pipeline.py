"""Download, clean and engineer customer-level features from Online Retail II."""
from pathlib import Path
import logging
import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
RAW = Path("data/raw")
PROCESSED = Path("data/processed")

def load_transactions() -> pd.DataFrame:
    """Fetch the UCI Online Retail II dataset."""
    dataset = fetch_ucirepo(id=502)
    df = dataset.data.features.copy()
    df.columns = [str(c).strip().replace(" ", "") for c in df.columns]
    # UCI field names are Invoice, StockCode, Description, Quantity,
    # InvoiceDate, Price, CustomerID, Country.
    return df

def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply documented transaction cleaning rules."""
    df = df.copy()
    df.columns = [str(c).strip().replace(" ", "") for c in df.columns]
    required = {"Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "CustomerID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate", "Quantity", "Price", "CustomerID"])
    df = df.drop_duplicates()
    # Keep returns/cancellations in a separate signed field; positive purchases
    # are used for purchase-frequency and revenue features.
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["IsReturn"] = (df["Quantity"] < 0) | (df["Invoice"].astype(str).str.startswith("C"))
    df["CustomerID"] = df["CustomerID"].astype("int64").astype(str)
    df = df[df["Price"] > 0]
    return df.sort_values("InvoiceDate")

def build_customer_features(df: pd.DataFrame, prediction_days: int = 90):
    """Build point-in-time features and a forward-looking 90-day churn label."""
    df = clean_transactions(df)
    max_date = df["InvoiceDate"].max().normalize()
    cutoff = max_date - pd.Timedelta(days=prediction_days)
    hist = df[(df["InvoiceDate"] < cutoff) & (~df["IsReturn"]) & (df["Quantity"] > 0)].copy()
    future = df[(df["InvoiceDate"] >= cutoff) & (df["InvoiceDate"] < cutoff + pd.Timedelta(days=prediction_days)) &
                (~df["IsReturn"]) & (df["Quantity"] > 0)].copy()
    if hist.empty:
        raise ValueError("Not enough historical data to create the observation window.")
    agg = hist.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
        avg_order_value=("Revenue", "mean"),
        total_items=("Quantity", "sum"),
        unique_products=("StockCode", "nunique"),
        active_days=("InvoiceDate", "nunique"),
        return_lines=("IsReturn", "sum"),
    )
    agg["recency"] = (cutoff - agg["last_purchase"]).dt.days.clip(lower=0)
    agg["avg_basket_size"] = agg["total_items"] / agg["frequency"].clip(lower=1)
    agg["return_rate"] = agg["return_lines"] / (agg["return_lines"] + agg["frequency"]).clip(lower=1)
    future_customers = set(future["CustomerID"].unique())
    agg["churn"] = (~agg.index.isin(future_customers)).astype(int)
    # Historical value proxy: observed net spend per customer in the observation window.
    agg["clv"] = agg["monetary"]
    agg["engagement_score"] = (
        0.5 * (1 / (1 + agg["recency"])) +
        0.3 * (agg["frequency"] / (agg["frequency"].max() + 1e-9)) +
        0.2 * (agg["monetary"] / (agg["monetary"].max() + 1e-9))
    )
    features = agg.drop(columns=["last_purchase", "return_lines"], errors="ignore")
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0)
    return features, cutoff

def main():
    """Run the complete raw-to-feature pipeline."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    logging.info("Fetching Online Retail II from UCI...")
    raw = load_transactions()
    RAW.mkdir(parents=True, exist_ok=True)
    logging.info("Building point-in-time customer features...")
    features, cutoff = build_customer_features(raw)
    output = PROCESSED / "customer_features.csv"
    features.to_csv(output, index_label="CustomerID")
    logging.info("Saved %s customers to %s (prediction window starts %s)", len(features), output, cutoff.date())

if __name__ == "__main__":
    main()
