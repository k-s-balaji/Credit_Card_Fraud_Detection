"""Step 6: save the model, then load it later to predict on new transactions."""
import os
import joblib
import pandas as pd

from config import MODEL_DIR, SCALE_COLS


def save_artifacts(model, scaler, columns):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, f"{MODEL_DIR}/fraud_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(list(columns), f"{MODEL_DIR}/feature_columns.pkl")
    print("Model, scaler and column list saved to", MODEL_DIR)


def predict_fraud(transaction):
    """transaction = dict with the 30 raw features (Time, V1-V28, Amount)."""
    model = joblib.load(f"{MODEL_DIR}/fraud_model.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    columns = joblib.load(f"{MODEL_DIR}/feature_columns.pkl")

    row = pd.DataFrame([transaction], columns=columns)
    row[SCALE_COLS] = scaler.transform(row[SCALE_COLS])
    prediction = model.predict(row)[0]
    probability = model.predict_proba(row)[0][1]
    print("Prediction:", "Potential fraud" if prediction == 1 else "Likely legitimate")
    print("Fraud probability:", round(probability * 100, 2), "%")
    return prediction
