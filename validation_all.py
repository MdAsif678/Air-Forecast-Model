# ==============================================================================
# CROSS-DATASET VALIDATION
# The models were trained on city_day.csv. Here the SAVED models are tested,
# without retraining, on two other datasets:
#   station_day.csv  (India, per station)
#   beijing_day.csv  (China, per station)
# Run aqi_main.py FIRST, it saves the models this file loads.
# ==============================================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, confusion_matrix

# 1. Load the saved models
rf_reg = joblib.load("best_regressor_rf.pkl")
final_clf = joblib.load("best_classifier.pkl")
scaler = joblib.load("feature_Scaler.pkl")
features = joblib.load("features.pkl")
train_medians = joblib.load("train_medians.pkl")


# 2. Prepare a dataset exactly like the training data
def prepare(file):
    df = pd.read_csv(file)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["StationId", "Date"])

    df["Previous AQI"] = df.groupby("StationId")["AQI"].shift(1)
    df["Next AQI"] = df.groupby("StationId")["AQI"].shift(-1)
    df["Previous Date"] = df.groupby("StationId")["Date"].shift(1)
    df["Next Date"] = df.groupby("StationId")["Date"].shift(-1)

    # Keep only rows where yesterday and tomorrow are really consecutive days
    consecutive_condition = (
        (df["Date"] - df["Previous Date"] == pd.Timedelta(days=1)) &
        (df["Next Date"] - df["Date"] == pd.Timedelta(days=1))
    )
    df = df[consecutive_condition].copy()

    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    df = df.dropna(subset=["AQI", "Previous AQI", "PM2.5", "NO2", "CO", "Next AQI"])
    df = df[(df["AQI"] <= 500) & (df["Next AQI"] <= 500)].copy()
    df["Unhealthy Next Day"] = (df["Next AQI"] > 100).astype(int)

    # Fill missing values with the TRAINING medians
    for column, median in train_medians.items():
        df[column] = df[column].fillna(median)
    return df


# 3. Test the saved models on a dataset
def test(file):
    df = prepare(file)
    X = scaler.transform(df[features])          # the SAVED scaler from training
    y_reg = df["Next AQI"]
    y_clf = df["Unhealthy Next Day"]

    print("\n" + "="*25, file, "="*25)
    print(f"Rows tested: {len(df)}    Unhealthy days: {y_clf.mean()*100:.1f}%")

    # Regression: tomorrow's AQI
    baseline_rmse = np.sqrt(mean_squared_error(y_reg, df["AQI"]))     # baseline: tomorrow = today
    rf_rmse = np.sqrt(mean_squared_error(y_reg, rf_reg.predict(X)))
    print(f"RMSE   Baseline: {baseline_rmse:.2f}   Random Forest: {rf_rmse:.2f}")

    # Classification: will tomorrow be unhealthy?
    rule_pred = (df["AQI"] > 100).astype(int)                         # baseline: today > 100
    model_pred = final_clf.predict(X)
    print(f"Baseline rule   Accuracy: {accuracy_score(y_clf, rule_pred):.4f}   F1: {f1_score(y_clf, rule_pred):.4f}")
    print(f"Final model     Accuracy: {accuracy_score(y_clf, model_pred):.4f}   "
          f"Precision: {precision_score(y_clf, model_pred):.4f}   "
          f"Recall: {recall_score(y_clf, model_pred):.4f}   F1: {f1_score(y_clf, model_pred):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_clf, model_pred))


test("station_day.csv")
test("beijing_day.csv")
