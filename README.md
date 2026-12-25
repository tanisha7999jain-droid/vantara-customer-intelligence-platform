
# Vantara Customer Intelligence Platform

An AI-powered customer analytics project built using the **Online Retail II** dataset from the UCI Machine Learning Repository.

The platform focuses on customer transaction analysis, churn prediction, historical customer spending estimation, and customer behavior insights.

## Project Features

- Loads the Online Retail II dataset using `ucimlrepo` (UCI Dataset ID: 502).
- Cleans and preprocesses customer transaction data.
- Performs customer-level RFM and behavioral feature engineering.
- Calculates customer return behavior features.
- Creates a time-based 90-day customer churn target.
- Trains Logistic Regression and Random Forest churn prediction models.
- Trains a Random Forest regression model for historical customer spending estimation.
- Evaluates models using accuracy, ROC-AUC, MAE, and R² metrics.
- Saves trained model artifacts.
- Provides a FastAPI backend for customer predictions.
- Provides a Streamlit dashboard for customer analytics and visualization.
- Includes basic automated tests for data processing and feature engineering.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- FastAPI
- Streamlit
- Plotly
- Joblib
- Pytest
- UCI Machine Learning Repository

## Dataset

**Online Retail II**

Source: UCI Machine Learning Repository

Dataset ID: 502

URL: https://archive.ics.uci.edu/dataset/502/online+retail+ii

The dataset contains online retail transaction records used for customer behavior analysis and machine learning.

## Important Scope and Limitations

This repository represents an initial MVP implementation and does not yet fulfill every requirement in the complete project specification.

Current limitations and future development areas include:

- XGBoost, LightGBM, KNN and SVM model implementation.
- ANN, LSTM and autoencoder development.
- K-Means and Gaussian Mixture clustering implementation and evaluation.
- SHAP and LIME explainability.
- PostgreSQL database integration.
- Advanced product recommendation and next-purchase prediction.
- Docker end-to-end validation.
- Expanded automated testing and 70% test coverage.
- Formal architecture and entity-relationship diagrams.

**CLV clarification:** The current customer value model estimates historical spending using available customer features. It is a historical spending proxy, not a true prediction of future customer lifetime value.

Actual model performance metrics will be available after running the pipeline and training process on the dataset. Execution and end-to-end validation are still pending.

## Requirements

- Python 3.10 or a compatible version supported by the project dependencies.
- Internet connection for the initial dataset download.
- Git.

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/tanisha7999jain-droid/vantara-customer-intelligence-platform.git
cd vantara-customer-intelligence-platform
```

Create and activate a virtual environment on Windows:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the data pipeline:

```bash
python -m src.pipeline
```

Train the machine learning models:

```bash
python -m src.train
```

Start the FastAPI backend:

```bash
uvicorn api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Start the Streamlit dashboard in a separate terminal:

```bash
streamlit run frontend/dashboard.py
```

## Running Tests

```bash
pytest tests/
```

## Repository Structure

```text
vantara-customer-intelligence-platform/
│
├── api/
│   └── main.py
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── frontend/
│   └── dashboard.py
│
├── models_artifacts/
│
├── src/
│   ├── __init__.py
│   ├── pipeline.py
│   └── train.py
│
├── tests/
│   └── test_features.py
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Dataset Attribution

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/502/online+retail+ii

Dataset distributed under CC BY 4.0.

This project is developed for educational and learning purposes.

