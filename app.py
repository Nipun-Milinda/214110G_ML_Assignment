import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

MODEL_DIR = "saved_models"
DATA_PATH = "paddy_statistics_all_seasons.csv"


@st.cache_resource
def load_model_and_artifacts():
    """Load model and preprocessing artifacts (no scaler - tree model)."""
    model = joblib.load(os.path.join(MODEL_DIR, "paddy_model.joblib"))
    encoder = joblib.load(os.path.join(MODEL_DIR, "district_encoder.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
    return model, encoder, feature_cols


@st.cache_data
def load_sample_data():
    """Load dataset for quick prediction mode."""
    df = pd.read_csv(DATA_PATH)
    df = df[df["District"] != "SRI LANKA"]
    return df


@st.cache_data
def load_preprocessed_for_quick_predict():
    """Load preprocessed df and feature_cols for Quick Predict."""
    from train_model import load_and_preprocess
    X, y, df, encoder, feature_cols = load_and_preprocess()
    return df, feature_cols


def prepare_features_custom(
    gross_sown_all, gross_harv_all, yield_avg, net_havr,
    season_maha, year, district, encoder, feature_cols
):
    """Build feature vector for custom input. Lag1/Rolling2 set to 0 when unknown."""
    harv_sown_ratio = (gross_harv_all / gross_sown_all) if gross_sown_all and gross_sown_all > 0 else 0.0
    covid_period = 1 if 2020 <= year <= 2021 else 0
    economic_crisis = 1 if 2022 <= year <= 2023 else 0
    numerics = np.array([[
        gross_sown_all, gross_harv_all, yield_avg, net_havr,
        0.0, 0.0,  # Lag1_Prod_MT, Rolling2_Prod_MT (unknown in custom mode)
        harv_sown_ratio, season_maha, covid_period, economic_crisis
    ]])
    district_oh = encoder.transform([[district]])
    return np.hstack([numerics, district_oh])


def main():
    st.set_page_config(
        page_title="Paddy Production Predictor",
        page_icon="🌾",
        layout="wide",
    )

    st.title("🌾 Paddy Production Prediction")
    st.markdown("*Predict next season's production for each district in Sri Lanka*")

    try:
        model, encoder, feature_cols = load_model_and_artifacts()
    except FileNotFoundError as e:
        st.error("Model not found. Please run `python train_model.py` first.")
        return

    districts = list(encoder.categories_[0])
    districts_sorted = sorted(districts)

    st.sidebar.header("Input Mode")
    input_mode = st.sidebar.radio(
        "Choose how to provide data",
        ["Quick Predict (from dataset)", "Custom Input (manual entry)"],
    )

    use_quick = input_mode == "Quick Predict (from dataset)"
    X_input = None
    current_prod = "N/A"
    selected_district = None
    season_maha = year = 0

    if use_quick:
        df_prep, _ = load_preprocessed_for_quick_predict()
        raw_df = load_sample_data()
        seasons = raw_df["Season"].dropna().unique().tolist()
        seasons = [s for s in seasons if "SRI LANKA" not in str(s)]

        col1, col2 = st.columns(2)
        with col1:
            selected_season = st.selectbox("Select Season", sorted(seasons, reverse=True))
        with col2:
            selected_district = st.selectbox("Select District", districts_sorted)

        match = df_prep[(df_prep["Season"] == selected_season) & (df_prep["District"] == selected_district)]
        if match.empty:
            st.warning("No data for this combination. Try another selection.")
        else:
            idx = match.index[0]
            X_input = df_prep.loc[idx, feature_cols].values.reshape(1, -1)
            current_prod = float(match.iloc[0]["Total_Prod_MT"])
            season_maha = 1 if "Maha" in str(selected_season) else 0
            year = int(str(selected_season).split("/")[0].split()[0]) if "/" in str(selected_season) else int(str(selected_season).split()[0])

        with st.expander("View input data", expanded=False):
            if not match.empty:
                st.dataframe(match[feature_cols].T, use_container_width=True, hide_index=True)
    else:
        st.subheader("Enter current season data")
        season_maha = 1 if st.radio("Season type", ["Maha", "Yala"], horizontal=True) == "Maha" else 0
        year = st.number_input("Year", min_value=2010, max_value=2030, value=2024)
        selected_district = st.selectbox("District", districts_sorted)
        st.markdown("**Numeric features (used by model)**")
        gross_sown_all = st.number_input("Gross_Sown_All (ha)", min_value=0.0, value=0.0, step=100.0, key="gross_sown")
        gross_harv_all = st.number_input("Gross_Harv_All (ha)", min_value=0.0, value=0.0, step=100.0, key="gross_harv")
        yield_avg = st.number_input("Yield_Avg (kg/ha)", min_value=0.0, value=0.0, step=100.0, key="yield_avg")
        net_havr = st.number_input("Net_Harv (ha)", min_value=0.0, value=0.0, step=100.0, key="net_havr")
        current_prod_mt = (gross_harv_all * yield_avg / 1000.0) if yield_avg else 0.0  # optional display
        X_input = prepare_features_custom(
            gross_sown_all, gross_harv_all, yield_avg, net_havr,
            season_maha, year, selected_district, encoder, feature_cols
        )

    if st.button("Predict Next Season Production", type="primary"):
        if X_input is None:
            st.error("No valid input. Select a season and district in Quick mode or fill Custom inputs.")
        else:
            try:
                pred = model.predict(X_input)[0]
                if not use_quick:
                    current_prod = float(current_prod_mt) if current_prod_mt else "N/A"

                st.success(f"**Predicted next season production: {pred:,.0f} MT**")
                if current_prod != "N/A":
                    st.info(f"Current season production: {current_prod:,.0f} MT")

                importance = pd.DataFrame({
                    "Feature": feature_cols,
                    "Importance": model.feature_importances_,
                }).sort_values("Importance", ascending=False)
                st.subheader("Feature importance (top 15)")
                top_n = importance.head(15)
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.barh(top_n["Feature"], top_n["Importance"], color="steelblue", alpha=0.8)
                ax.set_xlabel("Importance")
                ax.set_title("What drives the prediction?")
                ax.invert_yaxis()
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    st.divider()
    st.subheader("Model explanations")
    st.markdown("""
    The model uses **Gradient Boosting** with a **time-based split** (train on years ≤2019, test on later).
    Features: **Gross_Sown_All**, **Gross_Harv_All**, **Yield_Avg**, **Net_Harv**, **Lag1_Prod_MT**, **Rolling2_Prod_MT**,
    **Harv_Sown_Ratio**, **Season_Maha**, **Covid_Period** (2020–2021), **Economic_Crisis** (2022–2023), and **one-hot District**.
    No scaling (tree-based model).
    """)

    shap_dir = "explainability_outputs"
    if os.path.exists(os.path.join(shap_dir, "shap_summary.png")):
        with st.expander("View SHAP summary plot", expanded=False):
            st.image(os.path.join(shap_dir, "shap_summary.png"), use_container_width=True)
    if os.path.exists(os.path.join(shap_dir, "shap_bar.png")):
        with st.expander("View feature importance (mean |SHAP|)", expanded=False):
            st.image(os.path.join(shap_dir, "shap_bar.png"), use_container_width=True)

    st.sidebar.divider()
    st.sidebar.caption("ML Assignment - Paddy Production Prediction")


if __name__ == "__main__":
    main()
