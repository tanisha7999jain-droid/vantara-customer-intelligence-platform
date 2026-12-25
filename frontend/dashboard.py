"""Streamlit dashboard for Vantara Customer Intelligence Platform."""

from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Vantara Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "customer_features.csv"


@st.cache_data
def load_customer_data():
    """Load processed customer data."""
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


def main():
    st.title("Vantara Customer Intelligence Platform")
    st.markdown(
        "### AI-powered Customer Analytics and Insights"
    )

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Dashboard",
        ["Overview", "Churn Analysis", "Customer Value"]
    )

    df = load_customer_data()

    if df is None:
        st.warning(
            "Customer data is not available yet. "
            "Please run the data pipeline first."
        )
        st.code("python -m src.pipeline")
        return

    if df.empty:
        st.warning("The customer dataset is empty.")
        return

    if page == "Overview":
        show_overview(df)

    elif page == "Churn Analysis":
        show_churn_analysis(df)

    elif page == "Customer Value":
        show_customer_value(df)


def show_overview(df):
    """Display the main dashboard overview."""

    st.header("Customer Overview")

    total_customers = len(df)
    churn_rate = df["churn"].mean() * 100
    total_revenue = df["Monetary"].sum()
    average_spend = df["Monetary"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churn Rate", f"{churn_rate:.2f}%")
    col3.metric("Total Historical Revenue", f"{total_revenue:,.2f}")
    col4.metric("Average Customer Spend", f"{average_spend:,.2f}")

    st.subheader("Customer Churn Distribution")

    churn_data = (
        df["churn"]
        .value_counts()
        .rename(index={0: "Active", 1: "Churned"})
        .reset_index()
    )

    churn_data.columns = ["Customer Status", "Customers"]

    fig = px.pie(
        churn_data,
        names="Customer Status",
        values="Customers",
        title="Customer Status Distribution",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Data Preview")
    st.dataframe(df.head(20), use_container_width=True)


def show_churn_analysis(df):
    """Display customer churn analysis."""

    st.header("Customer Churn Analysis")

    churned = df[df["churn"] == 1]
    active = df[df["churn"] == 0]

    col1, col2 = st.columns(2)

    col1.metric("Churned Customers", f"{len(churned):,}")
    col2.metric("Active Customers", f"{len(active):,}")

    st.subheader("Churn by Customer Recency")

    fig = px.histogram(
        df,
        x="Recency",
        color="churn",
        nbins=30,
        title="Customer Recency Distribution",
        labels={"churn": "Churn Status"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Frequency vs Monetary Value")

    fig = px.scatter(
        df,
        x="Frequency",
        y="Monetary",
        color="churn",
        hover_data=["CustomerID"],
        title="Customer Purchase Behaviour",
        labels={"churn": "Churn Status"}
    )

    st.plotly_chart(fig, use_container_width=True)


def show_customer_value(df):
    """Display customer spending and value analysis."""

    st.header("Customer Value Analysis")

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Historical Spend",
        f"{df['Monetary'].mean():,.2f}"
    )

    col2.metric(
        "Maximum Historical Spend",
        f"{df['Monetary'].max():,.2f}"
    )

    st.subheader("Top 10 Customers by Historical Spending")

    top_customers = (
        df.nlargest(10, "Monetary")
        .reset_index(drop=True)
    )

    fig = px.bar(
        top_customers,
        x="CustomerID",
        y="Monetary",
        title="Top 10 Customers",
        labels={"Monetary": "Historical Spending"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Spending Distribution")

    fig = px.histogram(
        df,
        x="Monetary",
        nbins=40,
        title="Historical Customer Spending"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Customer value currently represents historical spending "
        "and is not a true future CLV prediction."
    )


if __name__ == "__main__":
    main()
