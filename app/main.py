from fastapi import FastAPI
import joblib
import pandas as pd

from pathlib import Path

app = FastAPI(
    title="Customer Segmentation API",
    description="API for customer segmentation using K-Means",
    version="1.0"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load trained models
model = joblib.load(MODEL_DIR / "kmeans_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")


@app.get("/")
def home():
    return {
        "message": "Welcome to Customer Segmentation API"
    }


@app.post("/predict")
def predict_customer(
    annual_income: float,
    spending_score: float
):

    customer = pd.DataFrame({
        "Annual Income (k$)": [annual_income],
        "Spending Score (1-100)": [spending_score]
    })

    customer_scaled = scaler.transform(customer)

    prediction = model.predict(customer_scaled)

    return {
        "annual_income": annual_income,
        "spending_score": spending_score,
        "predicted_cluster": int(prediction[0])
    }