import pandas as pd
from src.pipeline import clean_transactions, build_customer_features

def sample_data():
    return pd.DataFrame({
        "Invoice": ["100", "101", "102", "103"],
        "StockCode": ["A", "A", "B", "B"],
        "Description": ["item", "item", "other", "other"],
        "Quantity": [2, 1, 3, 1],
        "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-02-01", "2010-03-01", "2010-05-15"]),
        "Price": [10, 10, 5, 5],
        "CustomerID": [1, 1, 2, 2],
        "Country": ["UK", "UK", "UK", "UK"]
    })

def test_clean_transactions_removes_invalid_customer_rows():
    df = sample_data()
    df.loc[0, "CustomerID"] = None
    cleaned = clean_transactions(df)
    assert cleaned["CustomerID"].notna().all()

def test_feature_builder_returns_churn_target():
    features, cutoff = build_customer_features(sample_data(), prediction_days=30)
    assert "churn" in features.columns
    assert set(features["churn"].unique()).issubset({0, 1})
