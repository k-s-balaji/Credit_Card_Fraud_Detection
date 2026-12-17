"""Step 6: save a single pipeline artifact (with tuned threshold), then predict on new transactions."""
import os
import joblib
import pandas as pd

from config import MODEL_DIR, MODEL_BUNDLE_PATH


def save_artifacts(inference_pipeline, threshold, columns):
    """Save preprocessing + model + tuned threshold + column order in ONE file."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    bundle = {
        "pipeline": inference_pipeline,
        "threshold": float(threshold),
        "columns": list(columns),
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    print(f"Saved single inference bundle to {MODEL_BUNDLE_PATH} (threshold={threshold:.4f})")


def load_bundle(path=MODEL_BUNDLE_PATH):
    return joblib.load(path)


def predict_fraud(transaction, bundle=None):
    """transaction = dict with the 30 raw features (Time, V1-V28, Amount)."""
    if bundle is None:
        bundle = load_bundle()

    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]
    columns = bundle["columns"]

    row = pd.DataFrame([transaction], columns=columns)
    probability = float(pipeline.predict_proba(row)[0, 1])
    prediction = int(probability >= threshold)

    print("Prediction:", "Potential fraud" if prediction == 1 else "Likely legitimate")
    print(f"Fraud probability: {probability * 100:.2f}% (threshold: {threshold * 100:.2f}%)")
    return {
        "prediction": prediction,
        "fraud_probability": probability,
        "threshold": threshold,
    }
