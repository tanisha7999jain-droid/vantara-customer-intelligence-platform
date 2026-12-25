
"""Tests for Vantara customer data pipeline."""

import pandas as pd

from src.pipeline import clean_data, create_customer_features


def sample_transactions():
    """Create sample transaction data for testing."""

    return pd.DataFrame({
        "Invoice": [
            "1001", "1002", "1003", "1004", "1005", "1006"
        ],
        "StockCode": [
            "P01", "P02", "P01", "P03", "P02", "P04"
        ],
        "Description": [
            "Product A", "Product B", "Product A",
            "Product C", "Product B", "Product D"
        ],
        "Quantity": [2, 1, 3, 2, -1, 1],
        "InvoiceDate": [
            "2023-12-01",
            "2023-12-15",
            "2024-02-15",
            "2023-12-10",
            "2023-12-20",
            "2024-05-01"
        ],
        "Price": [10, 20, 10, 15, 20, 25],
        "Customer ID": [101, 102, 101, 103, 102, 104],
        "Country": ["United Kingdom"] * 6
    })


def test_clean_data_removes_returns():
    """Check that return transactions are removed."""

    data = clean_data(sample_transactions())

    assert (data["Quantity"] > 0).all()


def test_clean_data_calculates_total_amount():
    """Check that total amount is calculated correctly."""

    data = clean_data(sample_transactions())

    assert "TotalAmount" in data.columns
    assert (data["TotalAmount"] == data["Quantity"] * data["Price"]).all()


def test_create_customer_features():
    """Check that customer features are generated."""

    data = clean_data(sample_transactions())
    features = create_customer_features(data)

    expected_columns = [
        "Recency",
        "Frequency",
        "Monetary",
        "AverageOrderValue",
        "TotalQuantity",
        "UniqueProducts",
        "CustomerTenure",
        "PurchaseFrequency",
        "AverageMonthlySpend",
        "churn",
        "clv"
    ]

    for column in expected_columns:
        assert column in features.columns

    assert len(features) > 0


def test_churn_labels():
    """Check that churn labels are generated correctly."""

    data = clean_data(sample_transactions())
    features = create_customer_features(data)

    assert features.loc[101, "churn"] == 0
    assert features.loc[102, "churn"] == 1


def test_customer_features_have_valid_values():
    """Check that customer features contain valid values."""

    data = clean_data(sample_transactions())
    features = create_customer_features(data)

    assert (features["Frequency"] > 0).all()
    assert (features["Monetary"] > 0).all()
    assert features["churn"].isin([0, 1]).all()

