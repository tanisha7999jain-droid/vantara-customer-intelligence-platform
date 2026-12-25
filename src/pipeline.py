
"""Data preparation pipeline for Vantara Customer Intelligence Platform."""

from pathlib import Path
from io import BytesIO
import logging
import urllib.request
import zipfile

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/"
    "502/online+retail+ii.zip"
)


def standardize_columns(df):
    """Standardize dataset column names."""

    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    df = df.rename(columns={
        "Customer ID": "CustomerID"
    })

    return df


def load_data():
    """Download and load both sheets of UCI Online Retail II."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / "online_retail_ii.zip"

    if not zip_path.exists():
        logging.info("Downloading Online Retail II dataset...")

        try:
            urllib.request.urlretrieve(DATASET_URL, zip_path)
        except Exception as error:
            raise RuntimeError(
                f"Dataset download failed: {error}"
            ) from error

    logging.info("Reading dataset ZIP file...")

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            workbook_names = [
                name for name in archive.namelist()
                if name.lower().endswith(".xlsx")
            ]

            if not workbook_names:
                raise FileNotFoundError(
                    "No Excel workbook found in downloaded ZIP file."
                )

            frames = []

            for workbook_name in workbook_names:
                logging.info("Reading workbook: %s", workbook_name)

                workbook_data = BytesIO(
                    archive.read(workbook_name)
                )

                sheets = pd.read_excel(
                    workbook_data,
                    sheet_name=None,
                    engine="openpyxl"
                )

                for sheet_name, sheet_df in sheets.items():
                    if not sheet_df.empty:
                        frames.append(sheet_df)

            if not frames:
                raise ValueError("Dataset contains no transaction records.")

            df = pd.concat(frames, ignore_index=True)

    except Exception as error:
        raise RuntimeError(
            f"Could not read the downloaded dataset: {error}"
        ) from error

    df = standardize_columns(df)

    logging.info("Dataset loaded successfully: %s rows", len(df))

    return df


def prepare_transactions(df):
    """Convert transaction columns into usable data types."""

    df = standardize_columns(df)

    required = [
        "CustomerID",
        "InvoiceDate",
        "Quantity",
        "Price",
        "Invoice",
        "StockCode"
    ]

    missing = [
        column for column in required
        if column not in df.columns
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

    df = df.dropna(
        subset=[
            "CustomerID",
            "InvoiceDate",
            "Quantity",
            "Price"
        ]
    )

    df = df[df["CustomerID"] > 0].copy()

    df["IsReturn"] = (
        (df["Quantity"] < 0) |
        df["Invoice"].astype(str).str.startswith("C")
    )

    df["TotalAmount"] = (
        df["Quantity"] * df["Price"]
    )

    return df


def clean_data(df):
    """Clean transactions and retain valid purchases."""

    df = prepare_transactions(df)

    purchases = df[
        (~df["IsReturn"]) &
        (df["Quantity"] > 0) &
        (df["Price"] > 0)
    ].copy()

    logging.info(
        "Valid purchase transactions: %s",
        len(purchases)
    )

    return purchases


def create_customer_features(df, all_transactions=None):
    """Create customer-level features and churn labels."""

    if df.empty:
        raise ValueError(
            "No valid purchase transactions found."
        )

    df = df.copy()

    max_date = df["InvoiceDate"].max()
    snapshot_date = max_date - pd.Timedelta(days=90)

    historical = df[
        df["InvoiceDate"] <= snapshot_date
    ].copy()

    future = df[
        (df["InvoiceDate"] > snapshot_date) &
        (df["InvoiceDate"] <= max_date)
    ].copy()

    if historical.empty:
        raise ValueError(
            "Not enough historical data to create customer features."
        )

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

    features["CustomerTenure"] = (
        features["LastPurchase"] -
        features["FirstPurchase"]
    ).dt.days

    features["PurchaseFrequency"] = (
        features["Frequency"] /
        (features["CustomerTenure"].clip(lower=1) / 30)
    )

    features["AverageMonthlySpend"] = (
        features["Monetary"] /
        (features["CustomerTenure"].clip(lower=30) / 30)
    )

    if all_transactions is not None:
        transactions = all_transactions.copy()

        historical_returns = transactions[
            (transactions["InvoiceDate"] <= snapshot_date) &
            (transactions["IsReturn"])
        ]

        return_features = historical_returns.groupby(
            "CustomerID"
        ).agg(
            ReturnCount=("Invoice", "nunique"),
            ReturnedQuantity=(
                "Quantity",
                lambda values: values.abs().sum()
            )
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

    future_customers = set(
        future["CustomerID"].unique()
    )

    features["churn"] = (
        ~features.index.isin(future_customers)
    ).astype(int)

    # Historical spending proxy, not predicted future CLV.
    features["clv"] = features["Monetary"]

    features = features.drop(
        columns=["FirstPurchase", "LastPurchase"]
    )

    features.index.name = "CustomerID"

    return features


def main():
    """Run the complete customer data preparation pipeline."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Starting Vantara data pipeline...")

    df = load_data()

    raw_file = RAW_DIR / "online_retail_ii.csv"
    df.to_csv(raw_file, index=False)

    logging.info("Raw dataset saved to %s", raw_file)

    all_transactions = prepare_transactions(df)

    clean_df = all_transactions[
        (~all_transactions["IsReturn"]) &
        (all_transactions["Quantity"] > 0) &
        (all_transactions["Price"] > 0)
    ].copy()

    logging.info(
        "Clean purchase records: %s",
        len(clean_df)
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


