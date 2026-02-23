import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

MODEL_DIR = "saved_models"
OUTPUT_DIR = "explainability_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_artifacts():
    """Load trained model and preprocessing artifacts."""
    model = joblib.load(os.path.join(MODEL_DIR, "paddy_model.joblib"))
    _encoder = joblib.load(os.path.join(MODEL_DIR, "district_encoder.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
    return model, feature_cols


def run_shap_analysis(model, X_sample, feature_cols):
    """
    Run SHAP (SHapley Additive exPlanations) analysis.
    Explains individual predictions and global feature importance.
    """
    # TreeExplainer for Gradient Boosting (tree-based model)
    explainer = shap.TreeExplainer(model, X_sample, feature_names=feature_cols)
    shap_values = explainer.shap_values(X_sample, check_additivity=False)
    
    return explainer, shap_values


def main():
    print("=" * 60)
    print("Explainability & Interpretation")
    print("=" * 60)
    
    # Load model and feature metadata
    print("\n[1] Loading model and preprocessing data...")
    model, feature_cols = load_artifacts()
    
    # Reload and preprocess data (same as train_model.py)
    from train_model import load_and_preprocess
    # X contains only rows with valid Next_Prod_MT; df contains all rows.
    X, y, df, _, _ = load_and_preprocess()
    
    # Use a sample for SHAP (faster)
    sample_size = min(200, len(X))
    np.random.seed(42)
    idx = np.random.choice(len(X), sample_size, replace=False)
    # Keep as DataFrame so feature names are preserved
    X_sample = X.iloc[idx]
    
    print(f"   Using {sample_size} samples for SHAP analysis")
    
    # SHAP analysis
    print("\n[2] Computing SHAP values...")
    explainer, shap_values = run_shap_analysis(model, X_sample, feature_cols)
    
    # 1. Summary plot (beeswarm)
    print("   Creating SHAP summary plot...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_cols, show=False)
    plt.title("SHAP Summary - Feature Impact on Next Season Production")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()
    
    # 2. Bar plot (mean |SHAP|)
    print("   Creating SHAP bar plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_cols, plot_type="bar", show=False)
    plt.title("Mean |SHAP| - Global Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    
    # 3. Dependence plot for top 2 features
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-2:][::-1]
    
    for i, idx in enumerate(top_indices):
        feat = feature_cols[idx]
        print(f"   Creating dependence plot for {feat}...")
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(
            idx, shap_values, X_sample,
            feature_names=feature_cols,
            show=False
        )
        plt.title(f"SHAP Dependence: {feat}")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"shap_dependence_{feat}.png"), dpi=150, bbox_inches="tight")
        plt.close()
    
    # 4. Save feature importance table
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "model_importance": model.feature_importances_
    }).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)
    
    print(f"\n   Outputs saved to: {OUTPUT_DIR}/")
    print("   - shap_summary.png")
    print("   - shap_bar.png")
    print("   - shap_dependence_*.png")
    print("   - feature_importance.csv")
    
    # Print interpretation summary
    print("\n" + "=" * 60)
    print("Interpretation Summary")
    print("=" * 60)
    print("\nTop influential features (by mean |SHAP|):")
    for _, row in importance_df.head(5).iterrows():
        print(f"   - {row['feature']}: {row['mean_abs_shap']:.2f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
