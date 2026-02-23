import os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "paddy_statistics_all_seasons.csv"
MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)


def parse_season(season_str):
    season_str = str(season_str)
    if "Maha" in season_str:
        year = int(season_str.split("/")[0])
        return (year, 1)
    elif "Yala" in season_str:
        year = int(season_str.split()[0])
        return (year, 0)
    return (0, 0)


def load_and_preprocess(data_path=DATA_PATH):
    df = pd.read_csv(data_path)

    # Remove national aggregate
    df = df[df["District"] != "SRI LANKA"].copy()

    # Sort by district and time
    df["_season_sort"] = df["Season"].apply(parse_season)
    df = df.sort_values(["District", "_season_sort"])

    # Convert numeric columns
    numeric_cols_base = [
        "Gross_Sown_All",
        "Gross_Harv_All",
        "Yield_Avg",
        "Net_Harv",
        "Total_Prod_MT"
    ]

    for col in numeric_cols_base:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Extract year safely
    def extract_year(s):
        s = str(s)
        if "/" in s:
            return int(s.split("/")[0])
        elif " " in s:
            return int(s.split()[0])
        return 2000

    df["Year"] = df["Season"].apply(extract_year)

    # Create next season target (NaN for last season per district)
    df["Next_Prod_MT"] = df.groupby("District")["Total_Prod_MT"].shift(-1)

    # Keep all rows so app can use latest season (e.g. 2024/2025 Maha) for prediction
    df["Lag1_Prod_MT"] = df.groupby("District")["Total_Prod_MT"].shift(1)

    df["Rolling2_Prod_MT"] = (
        df.groupby("District")["Total_Prod_MT"]
        .transform(lambda x: x.shift(1).rolling(2, min_periods=1).mean())
    )

    df["Harv_Sown_Ratio"] = np.where(
        df["Gross_Sown_All"] > 0,
        df["Gross_Harv_All"] / df["Gross_Sown_All"],
        0
    )

    # Crisis Indicators
    df["Covid_Period"] = df["Year"].apply(lambda x: 1 if 2020 <= x <= 2021 else 0)
    df["Economic_Crisis"] = df["Year"].apply(lambda x: 1 if 2022 <= x <= 2023 else 0)

    # Encode Season
    df["Season_Maha"] = df["Season"].apply(lambda x: 1 if "Maha" in str(x) else 0)

    # One-hot encode District
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    district_encoded = encoder.fit_transform(df[["District"]])
    district_cols = encoder.get_feature_names_out(["District"])
    district_df = pd.DataFrame(district_encoded, columns=district_cols, index=df.index)

    df = pd.concat([df, district_df], axis=1)

    # Final feature columns
    feature_cols = [
        "Gross_Sown_All",
        "Gross_Harv_All",
        "Yield_Avg",
        "Net_Harv",
        "Lag1_Prod_MT",
        "Rolling2_Prod_MT",
        "Harv_Sown_Ratio",
        "Season_Maha",
        "Covid_Period",
        "Economic_Crisis"
    ] + list(district_cols)

    for col in feature_cols:
        df[col] = df[col].fillna(df[col].median())

    valid = df["Next_Prod_MT"].notna()
    X = df.loc[valid, feature_cols]
    y = df.loc[valid, "Next_Prod_MT"]

    return X, y, df, encoder, feature_cols


def main():
    print("=" * 60)
    print("Paddy Production Forecasting (Time-Based Split)")
    print("=" * 60)

    X, y, df, encoder, feature_cols = load_and_preprocess()

    df_valid = df[df["Next_Prod_MT"].notna()]
    train_df = df_valid[df_valid["Year"] <= 2019]
    test_df = df_valid[df_valid["Year"] > 2019]

    X_train = train_df[feature_cols]
    y_train = train_df["Next_Prod_MT"]

    X_test = test_df[feature_cols]
    y_test = test_df["Next_Prod_MT"]

    print(f"\nTrain size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")

    model = GradientBoostingRegressor(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_split=10,
        min_samples_leaf=8,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    print("\nPerformance:")
    print(f"Train R²: {r2_score(y_train, pred_train):.4f}")
    print(f"Test  R²: {r2_score(y_test, pred_test):.4f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, pred_test)):.2f}")
    print(f"Test MAE: {mean_absolute_error(y_test, pred_test):.2f}")

    joblib.dump(model, os.path.join(MODEL_DIR, "paddy_model.joblib"))
    joblib.dump(encoder, os.path.join(MODEL_DIR, "district_encoder.joblib"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_columns.joblib"))

    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(data=importance.head(15),
                x="importance",
                y="feature",
                color="steelblue")
    plt.title("Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "feature_importance.png"))
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, pred_test, alpha=0.5)
    max_val = max(y_test.max(), pred_test.max())
    plt.plot([0, max_val], [0, max_val], "r--")
    plt.xlabel("Actual Production")
    plt.ylabel("Predicted Production")
    plt.title("Actual vs Predicted (Test)")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "actual_vs_predicted.png"))
    plt.close()

    print("\nModel & plots saved in 'saved_models/' directory.")
    print("Done.")


if __name__ == "__main__":
    main()