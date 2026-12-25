"""Tests for Vantara customer data pipeline."""

import pandas as pd

from src.pipeline import clean_data, create_customer_features


def sample_transactions():
    """Create sample transaction data for testing."""

    return pd.DataFrame({
        "Invoice": [
            "1001", "1002", "1003", "1004", "C1005"
        ],
        "StockCode": [
            "P01", "P02", "P01", "P03", "P02"
        ],
        "Description": [
            "Product A", "Product B", "Product A",
            "Product C", "Product B"
        ],
        "Quantity": [2, 1, 3, 2, -1],
        "InvoiceDate": [
            "2024-02-01",
            "2024-02-15",
            "2024-05-01",
            "2024-02-10",
            "2024-02-20"
        ],
        "Price": [10, 20, 10, 15, 20],
        "Customer ID": [101, 102, 101, 103, 102],
        "Country": ["United Kingdom"] * 5
    })


def test_clean_data_removes_returns():
    """Check that return transactions are excluded."""

    df = sample_transactions()
    cleaned = clean_data(df)

    assert (cleaned["Quantity"] > 0).all()
    assert (cleaned["Price"] > 0).all()
    assert "TotalAmount" in cleaned.columns
    assert "IsReturn" in cleaned.columns


def test_clean_data_calculates_total_amount():
    """Check total transaction amount calculation."""

    df = sample_transactions()
    cleaned = clean_data(df)

    assert (
        cleaned["TotalAmount"]
        == cleaned["Quantity"] * cleaned["Price"]
    ).all()


def test_create_customer_features():
    """Check customer-level feature generation."""

    df = sample_transactions()
    cleaned = clean_data(df)

    features = create_customer_features(cleaned)

    assert not features.empty
    assert "Recency" in features.columns
    assert "Frequency" in features.columns
    assert "Monetary" in features.columns
    assert "churn" in features.columns
    assert "clv" in features.columns


def test_churn_labels():
    """Check churn labels for customers."""

    df = sample_transactions()
    cleaned = clean_data(df)

    features = create_customer_features(cleaned)

    # Customer 101 purchased in the future period.
    assert features.loc[101, "churn"] == 0

    # Customer 102 did not purchase in the future period.
    assert features.loc[102, "churn"] == 1


def test_customer_features_have_valid_values():
    """Check basic feature values."""

    df = sample_transactions()
    cleaned = clean_data(df)

    features = create_customer_features(cleaned)

    assert (features["Monetary"] > 0).all()
    assert (features["Frequency"] > 0).all()
    assert features["churn"].isin([0, 1]).all()
