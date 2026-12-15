
import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning Based Fraud Detection Application")

# Load dataset
if not os.path.exists("data/creditcard.csv"):
    st.error("Dataset not found!")
    st.stop()

df = pd.read_csv("data/creditcard.csv")

# Load model and scaler
@st.cache_resource
def load_models():
    model = joblib.load("models/random_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

model, scaler = load_models()

# Sidebar
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Fraud Prediction",
        "Dataset Analysis",
        "Model Performance",
        "Model Comparison"
    ]
)

# Dashboard
if page == "Dashboard":

    st.header("Project Overview")

    total = len(df)
    fraud = int(df["Class"].sum())
    legitimate = total - fraud

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", f"{total:,}")
    col2.metric("Fraud Transactions", f"{fraud:,}")
    col3.metric("Legitimate Transactions", f"{legitimate:,}")

    chart = pd.DataFrame({
        "Transaction": ["Legitimate", "Fraud"],
        "Count": [legitimate, fraud]
    })

    fig = px.pie(
        chart,
        names="Transaction",
        values="Count",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df.head(10))

# Fraud Prediction
elif page == "Fraud Prediction":

    st.header("Fraud Prediction")

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    if uploaded_file:

        data = pd.read_csv(uploaded_file)
        required = list(df.drop(columns=["Class"]).columns)

        if not all(col in data.columns for col in required):
            st.error("Invalid CSV columns!")

        elif data[required].isnull().any().any():
            st.error("CSV contains missing values!")

        elif not all(
            pd.api.types.is_numeric_dtype(data[col])
            for col in required
        ):
            st.error("All features must be numeric!")

        else:
            data = data[required].copy()

            data[["Time", "Amount"]] = scaler.transform(
                data[["Time", "Amount"]]
            )

            predictions = model.predict(data)
            probabilities = model.predict_proba(data)[:, 1]

            results = pd.DataFrame({
                "Prediction": [
                    "Fraud" if p == 1 else "Legitimate"
                    for p in predictions
                ],
                "Fraud Probability (%)": (
                    probabilities * 100
                ).round(2)
            })

            st.dataframe(results)

            st.metric(
                "Fraud Detected",
                int((predictions == 1).sum())
            )

            st.download_button(
                "Download Results",
                results.to_csv(index=False),
                "fraud_predictions.csv",
                "text/csv"
            )

    st.subheader("Sample Transaction Prediction")

    index = st.number_input(
        "Transaction Row",
        min_value=0,
        max_value=len(df) - 1,
        value=0
    )

    if st.button("Predict Transaction"):

        sample = df.drop(columns=["Class"]).iloc[
            [int(index)]
        ].copy()

        sample[["Time", "Amount"]] = scaler.transform(
            sample[["Time", "Amount"]]
        )

        prediction = model.predict(sample)[0]
        probability = model.predict_proba(sample)[0][1]

        if prediction == 1:
            st.error("Fraudulent Transaction")
        else:
            st.success("Legitimate Transaction")

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

# Dataset Analysis
elif page == "Dataset Analysis":

    st.header("Dataset Analysis")

    st.subheader("Transaction Amount Distribution")

    fig = px.histogram(
        df,
        x="Amount",
        color="Class",
        nbins=50
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Statistics")
    st.dataframe(df.describe())

    st.subheader("Class Distribution")
    st.bar_chart(df["Class"].value_counts())

# Model Performance
elif page == "Model Performance":

    st.header("Random Forest Model Performance")

    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv(
        "data/processed/y_test.csv"
    ).squeeze()

    predictions = model.predict(X_test)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{accuracy_score(y_test, predictions):.2%}"
    )

    col2.metric(
        "Precision",
        f"{precision_score(y_test, predictions, zero_division=0):.2%}"
    )

    col3.metric(
        "Recall",
        f"{recall_score(y_test, predictions, zero_division=0):.2%}"
    )

    col4.metric(
        "F1 Score",
        f"{f1_score(y_test, predictions, zero_division=0):.2%}"
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(pd.DataFrame(report).transpose())

# Model Comparison
elif page == "Model Comparison":

    st.header("Model Comparison")

    if os.path.exists("reports/model_comparison.csv"):

        results = pd.read_csv("reports/model_comparison.csv")

        st.dataframe(results, use_container_width=True)

        fig = px.bar(
            results,
            x="Model",
            y=["Accuracy", "Precision", "Recall", "F1 Score"],
            barmode="group",
            title="Model Performance Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Run model_comparison.py first.")

st.sidebar.divider()
st.sidebar.caption("Credit Card Fraud Detection | ML Project")
