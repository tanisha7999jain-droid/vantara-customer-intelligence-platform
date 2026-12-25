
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
    """Clean transaction data and identify returns."""

    df = df.copy()
    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        "Customer ID": "CustomerID"
    })

    required = [
        "CustomerID",
        "InvoiceDate",
        "Quantity",
        "Price",
        "Invoice",
        "StockCode"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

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
        "CustomerID",
        "InvoiceDate",
        "Quantity",
        "Price"
    ])

    df = df[df["CustomerID"] > 0].copy()

    # Identify return transactions before filtering.
    invoice_is_return = (
        df["Invoice"].astype(str).str.startswith("C")
    )

    df["IsReturn"] = (
        (df["Quantity"] < 0) |
        invoice_is_return
    )

    # Keep return transactions separately for analysis.
    df["TotalAmount"] = (
        df["Quantity"] * df["Price"]
    )

    # Keep only valid purchase transactions.
    purchases = df[
        (~df["IsReturn"]) &
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    return purchases


def create_customer_features(df, all_transactions=None):
    """Create customer-level features and churn labels."""

    if df.empty:
        raise ValueError("No valid purchase transactions found.")

    max_date = df["InvoiceDate"].max()

    snapshot_date = (
        max_date - pd.Timedelta(days=90)
    )

    future_end = max_date

    historical = df[
        df["InvoiceDate"] <= snapshot_date
    ].copy()

    future = df[
        (df["InvoiceDate"] > snapshot_date) &
        (df["InvoiceDate"] <= future_end)
    ].copy()

    if historical.empty:
        raise ValueError(
            "Not enough historical data to create features."
        )

    # Historical customer features.
    features = historical.groupby("CustomerID").agg(
        Recency=(
            "InvoiceDate",
            lambda x: (snapshot_date - x.max()).days
        ),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalAmount", "sum"),
        AverageOrderValue=("TotalAmount", "mean"),
        TotalQuantity=("Quantity", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        FirstPurchase=("InvoiceDate", "min"),
        LastPurchase=("InvoiceDate", "max")
    )

    # Customer purchase duration.
    features["CustomerTenure"] = (
        features["LastPurchase"] -
        features["FirstPurchase"]
    ).dt.days

    # Purchase frequency per month.
    features["PurchaseFrequency"] = (
        features["Frequency"] /
        (features["CustomerTenure"].clip(lower=1) / 30)
    )

    # Average monthly spending.
    features["AverageMonthlySpend"] = (
        features["Monetary"] /
        (features["CustomerTenure"].clip(lower=30) / 30)
    )

    # Return behaviour using historical transactions only.
    if all_transactions is not None:
        historical_returns = all_transactions[
            (all_transactions["InvoiceDate"] <= snapshot_date) &
            (all_transactions["IsReturn"])
        ]

        return_features = historical_returns.groupby(
            "CustomerID"
        ).agg(
            ReturnCount=("Invoice", "nunique"),
            ReturnedQuantity=("Quantity", lambda x: x.abs().sum())
        )

        features = features.join(
            return_features,
            how="left"
        )

    if "ReturnCount" not in features.columns:
        features["ReturnCount"] = 0
        features["ReturnedQuantity"] = 0

    features["ReturnCount"] = (
        features["ReturnCount"].fillna(0)
    )

    features["ReturnedQuantity"] = (
        features["ReturnedQuantity"].fillna(0)
    )

    # Churn: no purchase during the following 90 days.
    future_customers = set(
        future["CustomerID"].unique()
    )

    features["churn"] = (
        ~features.index.isin(future_customers)
    ).astype(int)

    # Historical spending proxy, NOT predicted future CLV.
    features["clv"] = features["Monetary"]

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

    # Save original downloaded data.
    df.to_csv(
        RAW_DIR / "online_retail_ii.csv",
        index=False
    )

    # Clean data while retaining return information.
    clean_df = clean_data(df)

    logging.info(
        "Valid purchase transactions: %s",
        len(clean_df)
    )

    # Keep the original cleaned transaction data for return analysis.
    all_transactions = df.copy()

    all_transactions.columns = (
        all_transactions.columns.str.strip()
    )

    all_transactions = all_transactions.rename(
        columns={"Customer ID": "CustomerID"}
    )

    all_transactions["CustomerID"] = pd.to_numeric(
        all_transactions["CustomerID"],
        errors="coerce"
    )

    all_transactions["InvoiceDate"] = pd.to_datetime(
        all_transactions["InvoiceDate"],
        errors="coerce"
    )

    all_transactions["Quantity"] = pd.to_numeric(
        all_transactions["Quantity"],
        errors="coerce"
    )

    all_transactions["Price"] = pd.to_numeric(
        all_transactions["Price"],
        errors="coerce"
    )

    all_transactions = all_transactions.dropna(
        subset=[
            "CustomerID",
            "InvoiceDate",
            "Quantity",
            "Price"
        ]
    )

    all_transactions = all_transactions[
        all_transactions["CustomerID"] > 0
    ].copy()

    all_transactions["IsReturn"] = (
        (all_transactions["Quantity"] < 0) |
        all_transactions["Invoice"].astype(str).str.startswith("C")
    )

    all_transactions["TotalAmount"] = (
        all_transactions["Quantity"] *
        all_transactions["Price"]
    )

    customer_features = create_customer_features(
        clean_df,
        all_transactions=all_transactions
    )

    output_file = (
        PROCESSED_DIR / "customer_features.csv"
    )

    customer_features.to_csv(output_file)

    logging.info(
        "Customer features saved to %s",
        output_file
    )

    logging.info(
        "Total customers: %s",
        len(customer_features)
    )

    logging.info(
        "Churn rate: %.2f%%",
        customer_features["churn"].mean() * 100
    )

    logging.info(
        "Average historical spending: %.2f",
        customer_features["clv"].mean()
    )

    logging.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()

