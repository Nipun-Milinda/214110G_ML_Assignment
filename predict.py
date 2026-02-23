import os
import joblib
import pandas as pd
from train_model import load_and_preprocess

MODEL_DIR = "saved_models"


def load_model():
    """Load trained model and preprocessing artifacts."""
    model = joblib.load(os.path.join(MODEL_DIR, "paddy_production_model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    le_district = joblib.load(os.path.join(MODEL_DIR, "label_encoder_district.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
    return model, scaler, le_district, feature_cols


def predict_next_production():
    """Predict next production for each district from latest data."""
    model, scaler, le_district, feature_cols = load_model()
    X, y, df, _, _ = load_and_preprocess()
    
    # Get predictions
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    
    # Create output DataFrame
    result = df[["Season", "District", "Total_Prod_MT"]].copy()
    result["Predicted_Next_Prod_MT"] = predictions
    result["Actual_Next_Prod_MT"] = y.values
    
    return result


if __name__ == "__main__":
    result = predict_next_production()
    print(result.head(20).to_string())
    print(f"\n... total {len(result)} rows")
    result.to_csv("predictions.csv", index=False)
    print("Saved to predictions.csv")
