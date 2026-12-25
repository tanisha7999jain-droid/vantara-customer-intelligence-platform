"""Streamlit dashboard for Vantara customer intelligence."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Vantara Customer Intelligence", layout="wide")
st.title("Vantara Customer Intelligence Platform")
st.caption("Customer churn, value and purchase behavior analytics")

data_path = Path("data/processed/customer_features.csv")
metrics_path = Path("models_artifacts/model_metrics.json")
if not data_path.exists():
    st.warning("No processed data found. Run `python -m src.pipeline` and `python -m src.train` from the project folder.")
    st.stop()

df = pd.read_csv(data_path)
if "CustomerID" not in df.columns:
    st.error("CustomerID column is missing from the processed dataset.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(df):,}")
c2.metric("Churn rate", f"{df['churn'].mean():.1%}")
c3.metric("Average spend", f"{df['monetary'].mean():,.2f}")
c4.metric("Average recency", f"{df['recency'].mean():.0f} days")

left, right = st.columns(2)
with left:
    st.subheader("Customer value distribution")
    st.plotly_chart(px.histogram(df, x="monetary", nbins=35, title="Historical customer spend"), use_container_width=True)
with right:
    st.subheader("Churn by recency")
    st.plotly_chart(px.box(df, x="churn", y="recency", title="Recency vs churn label"), use_container_width=True)

st.subheader("Customer table")
risk = df.sort_values(["churn", "monetary"], ascending=[False, False])
st.dataframe(risk.head(100), use_container_width=True)

if metrics_path.exists():
    st.subheader("Model evaluation")
    metrics = json.loads(metrics_path.read_text())
    st.json(metrics)
