"""Data preparation pipeline for Vantara Customer Intelligence Platform."""

from pathlib import Path
import logging

import pandas as pd
from ucimlrepo import fetch_ucirepo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def load_data():
    """Download and load the UCI Online Retail II dataset."""
    logging.info("Downloading Online Retail II dataset...")

    dataset = fetch_ucirepo(id=502)
    df = dataset.data.features.copy()

    logging.info("Dataset loaded: %s rows", len(df))
    return df


def clean_data(df):
    """Clean transaction data."""
    df = df.copy()

    df.columns = df.columns.str.strip()

    # Standardize column names
    df = df.rename(columns={
        "Customer ID": "CustomerID",
        "InvoiceDate": "InvoiceDate",
        "Price": "Price",
        "Quantity": "Quantity",
        "Invoice": "Invoice",
        "StockCode": "StockCode",
        "Description": "Description",
        "Country": "Country"
    })

    required = [
        "CustomerID", "InvoiceDate", "Quantity",
        "Price", "Invoice"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["CustomerID"] = pd.to_numeric(
        df["CustomerID"], errors="coerce"
    )
    df["Quantity"] = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )
    df["Price"] = pd.to_numeric(
        df["Price"], errors="coerce"
    )
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    df = df.dropna(subset=[
        "CustomerID", "InvoiceDate", "Quantity", "Price"
    ])

    # Remove invalid customer IDs
    df = df[df["CustomerID"] > 0]

    # Identify returned transactions
    df["IsReturn"] = (
        (df["Quantity"] < 0) |
        df["Invoice"].astype(str).str.startswith("C")
    )

    # Keep valid positive purchase transactions
    df = df[
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    df["TotalAmount"] = df["Quantity"] * df["Price"]

    return df


def create_customer_features(df):
    """Create customer-level features and churn labels."""

    max_date = df["InvoiceDate"].max()
    snapshot_date = max_date - pd.Timedelta(days=90)
    future_end = snapshot_date + pd.Timedelta(days=90)

    historical = df[df["InvoiceDate"] <= snapshot_date].copy()

    future = df[
        (df["InvoiceDate"] > snapshot_date) &
        (df["InvoiceDate"] <= future_end)
    ].copy()

    if historical.empty:
        raise ValueError("Not enough historical data to create features.")

    # Basic customer features
    features = historical.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x:
                 (snapshot_date - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalAmount", "sum"),
        AverageOrderValue=("TotalAmount", "mean"),
        TotalQuantity=("Quantity", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        FirstPurchase=("InvoiceDate", "min"),
        LastPurchase=("InvoiceDate", "max")
    )

    # Customer purchase duration
    features["CustomerTenure"] = (
        features["LastPurchase"] - features["FirstPurchase"]
    ).dt.days

    # Purchase frequency per month
    features["PurchaseFrequency"] = (
        features["Frequency"] /
        (features["CustomerTenure"].clip(lower=1) / 30)
    )

    # Monthly spending
    features["AverageMonthlySpend"] = (
        features["Monetary"] /
        (features["CustomerTenure"].clip(lower=30) / 30)
    )

    # Churn label: no purchase in the following 90 days
    future_customers = set(future["CustomerID"].unique())

    features["churn"] = (
        ~features.index.isin(future_customers)
    ).astype(int)

    # Historical spending proxy for CLV
    features["clv"] = features["Monetary"]

    # Remove date columns before model training
    features = features.drop(
        columns=["FirstPurchase", "LastPurchase"]
    )

    features.index.name = "CustomerID"

    return features


def main():
    """Run the complete customer data pipeline."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Starting Vantara data pipeline...")

    df = load_data()

    # Save original downloaded data
    df.to_csv(RAW_DIR / "online_retail_ii.csv", index=False)

    clean_df = clean_data(df)

    logging.info(
        "Cleaned transaction count: %s", len(clean_df)
    )

    customer_features = create_customer_features(clean_df)

    output_file = PROCESSED_DIR / "customer_features.csv"

    customer_features.to_csv(output_file)

    logging.info(
        "Customer features saved to %s", output_file
    )

    logging.info(
        "Total customers: %s", len(customer_features)
    )

    logging.info(
        "Churn rate: %.2f%%",
        customer_features["churn"].mean() * 100
    )

    logging.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
