# ==============================================================================
# GENERALIZATION ACROSS DATASETS
#   D1  city_day.csv     (India, per city)     -> training + internal test, in aqi_main.py
#   D2  station_day.csv  (India, per station)  -> external test
#   D3  Beijing Multi-Site Air Quality (UCI)   -> external test, another country
# Run aqi_main.py FIRST: this file only LOADS the models it saved. Nothing is retrained.
# ==============================================================================

import os, io, glob, zipfile, urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, mean_absolute_error, mean_squared_error, r2_score)

# ------------------------------------------------------------------------------
# 1. LOAD THE SAVED MODELS, SCALER AND SETTINGS (from aqi_main.py)
# ------------------------------------------------------------------------------
rf_reg = joblib.load("best_regressor_rf.pkl")
final_clf = joblib.load("best_classifier.pkl")
scaler = joblib.load("feature_Scaler.pkl")
features = joblib.load("features.pkl")                      # same columns, same order as training
train_medians = joblib.load("train_medians.pkl")            # medians from the city_day TRAINING data
final_name = type(final_clf).__name__

# ------------------------------------------------------------------------------
# 2. THE SAME PREPARATION AS aqi_main.py, FOR ANY DATASET
# ------------------------------------------------------------------------------
def prepare(raw, group):
    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values([group, "Date"])
    df["Previous AQI"] = df.groupby(group)["AQI"].shift(1)
    df["Next AQI"] = df.groupby(group)["AQI"].shift(-1)
    df["Previous Date"] = df.groupby(group)["Date"].shift(1)
    df["Next Date"] = df.groupby(group)["Date"].shift(-1)
    consecutive_condition = (
        (df["Date"] - df["Previous Date"] == pd.Timedelta(days=1)) &
        (df["Next Date"] - df["Date"] == pd.Timedelta(days=1))
    )
    df = df[consecutive_condition].copy()
    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df = df.dropna(subset=["AQI", "Previous AQI", "PM2.5", "NO2", "CO", "Next AQI"]).copy()
    df = df[(df["AQI"] <= 500) & (df["Next AQI"] <= 500)].copy()    # remove invalid AQI values
    df["Unhealthy Next Day"] = (df["Next AQI"] > 100).astype(int)
    return df

def model_inputs(df):
    X = df.reindex(columns=features).copy()                  # a column the dataset lacks becomes empty
    for column, median in train_medians.items():
        X[column] = X[column].fillna(median)                 # TRAINING medians, never the test set's own
    return X

# ------------------------------------------------------------------------------
# 3. LOAD D1 AND D2 (fetched from the project's GitHub repo if not uploaded)
# ------------------------------------------------------------------------------
REPO = "https://raw.githubusercontent.com/MdAsif678/Air-Forecast-Model/main/"
for f in ["city_day.csv", "station_day.csv"]:
    if not os.path.exists(f):
        urllib.request.urlretrieve(REPO + f, f)

d1_raw = pd.read_csv("city_day.csv")
d2_raw = pd.read_csv("station_day.csv")

# ------------------------------------------------------------------------------
# 4. LOAD D3 (BEIJING) AND PUT IT IN THE SAME DAILY FORMAT
#    The data is hourly and has no AQI, so the Indian AQI (CPCB method) is calculated:
#    each pollutant gets a sub-index on the 0-500 scale and the AQI is the highest one
#    (at least 3 pollutants, one of them PM2.5 or PM10). Hourly AQI uses 24-hour averages
#    for PM2.5, PM10, SO2, NO2 and the 8-hour maximum for CO and O3; the daily AQI is the
#    day's average. Checked on India's own hourly data (city_hour.csv), this method agrees
#    with city_day.csv's AQI on whether a day is above 100 on 96% of days.
# ------------------------------------------------------------------------------
UCI = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
if not glob.glob("beijing_hourly/**/PRSA_Data_*.csv", recursive=True):
    outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(UCI).read()))
    zipfile.ZipFile(io.BytesIO(outer.read("PRSA2017_Data_20130301-20170228.zip"))).extractall("beijing_hourly")

AQI_STEPS = [0, 50, 100, 200, 300, 400, 500]
BREAKPOINTS = {                                              # CO in mg/m3, the rest in ug/m3
    "PM2.5": [0, 30, 60, 90, 120, 250, 380],
    "PM10":  [0, 50, 100, 250, 350, 430, 510],
    "NO2":   [0, 40, 80, 180, 280, 400, 520],
    "SO2":   [0, 40, 80, 380, 800, 1600, 2000],
    "CO":    [0, 1, 2, 10, 17, 34, 51],
    "O3":    [0, 50, 100, 168, 208, 748, 1000],
}

def indian_aqi(values):
    sub = pd.DataFrame(index=values.index)
    for p, bp in BREAKPOINTS.items():
        x = values[p].to_numpy(dtype=float)
        sub[p] = np.where(np.isnan(x), np.nan, np.interp(x, bp, AQI_STEPS))
    valid = (sub.notna().sum(axis=1) >= 3) & sub[["PM2.5", "PM10"]].notna().any(axis=1)
    return sub.max(axis=1).where(valid)

hourly = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("beijing_hourly/**/PRSA_Data_*.csv", recursive=True))])
hourly["Date"] = pd.to_datetime(hourly[["year", "month", "day"]])
hourly["CO"] = hourly["CO"] / 1000                           # ug/m3 -> mg/m3, like the Indian data
hourly = hourly.sort_values(["station", "Date", "hour"]).reset_index(drop=True)

window = pd.DataFrame(index=hourly.index)
for p in ["PM2.5", "PM10", "SO2", "NO2"]:
    window[p] = hourly.groupby("station")[p].transform(lambda s: s.rolling(24, min_periods=16).mean())
for p in ["CO", "O3"]:
    window[p] = hourly.groupby("station")[p].transform(lambda s: s.rolling(8, min_periods=1).max())
hourly["AQI"] = indian_aqi(window)

pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
by_day = hourly.groupby(["station", "Date"])
d3_raw = by_day[pollutants].mean().where(by_day[pollutants].count() >= 16)   # needs 16 of 24 hours
d3_raw["AQI"] = by_day["AQI"].mean().round()
d3_raw = d3_raw.reset_index().rename(columns={"station": "StationId"})
print(f"Beijing: {len(hourly)} hourly rows -> {len(d3_raw)} daily rows")

# ------------------------------------------------------------------------------
# 5. PREPARE ALL THREE
# ------------------------------------------------------------------------------
d1 = prepare(d1_raw, "City")
d2 = prepare(d2_raw, "StationId")
d3 = prepare(d3_raw, "StationId")

# D1 internal test: the SAME 20% test rows as aqi_main.py (same data, same random_state)
_, X_d1, _, y_reg_d1, _, y_clf_d1 = train_test_split(
    d1[features], d1["Next AQI"], d1["Unhealthy Next Day"], test_size=0.20, random_state=42
)

tests = {
    "D1 city_day (internal test)": (model_inputs(X_d1), y_reg_d1, y_clf_d1),
    "D2 station_day (external)":   (model_inputs(d2), d2["Next AQI"], d2["Unhealthy Next Day"]),
    "D3 Beijing (external)":       (model_inputs(d3), d3["Next AQI"], d3["Unhealthy Next Day"]),
}

# ------------------------------------------------------------------------------
# 6. DATASET COMPARISON TABLE
# ------------------------------------------------------------------------------
print("\n" + "="*25, "Dataset Comparison", "="*25)
columns = ["AQI", "PM2.5", "PM10", "NO", "NO2", "NOx", "SO2", "CO", "O3"]
datasets = [
    ("D1 city_day.csv", d1_raw, d1, "City", "cities", "CPCB monitors, India (Kaggle)"),
    ("D2 station_day.csv", d2_raw, d2, "StationId", "stations", "CPCB monitors, India (Kaggle)"),
    ("D3 Beijing (UCI)", d3_raw, d3, "StationId", "stations", "Beijing monitors, China (UCI), hourly"),
]
dataset_rows = []
for name, raw, ready, group, unit, source in datasets:
    present = [c for c in columns if c in raw.columns]
    absent = [c for c in columns if c not in raw.columns]
    dates = pd.to_datetime(raw["Date"])
    unhealthy = ready["Unhealthy Next Day"].mean() * 100
    dataset_rows.append([name, len(raw), len(ready), f"{len(features) - len(absent)} of {len(features)}",
                         "Unhealthy next day", round(raw[present].isna().mean().mean() * 100, 1),
                         ", ".join(absent) or "-", f"{unhealthy:.1f}% / {100 - unhealthy:.1f}%",
                         f"{source}, {raw[group].nunique()} {unit}, {dates.min():%Y}-{dates.max():%Y}"])
dataset_df = pd.DataFrame(dataset_rows, columns=["Dataset", "Samples", "Usable Rows", "Features", "Target",
                                                 "Missing %", "Columns Absent", "Unhealthy / Healthy", "Collection"])
print(dataset_df.to_string(index=False))
print("Columns absent from a dataset are filled with the city_day training medians.")

# ------------------------------------------------------------------------------
# 7. TEST THE SAVED MODELS ON EVERY DATASET
# ------------------------------------------------------------------------------
print("\n" + "="*25, "Classification: Unhealthy Next Day", "="*25)
clf_rows, reg_rows, matrices = [], [], {}
for name, (X, y_reg, y_clf) in tests.items():
    X_scaled = scaler.transform(X)                           # the SAVED scaler, never a new one

    rule_preds = (X["AQI"] > 100).astype(int)                # baseline rule: tomorrow = today > 100
    clf_preds = final_clf.predict(X_scaled)
    for method, preds, score in [("Baseline rule (today>100)", rule_preds, X["AQI"]),
                                 ("Final model", clf_preds, final_clf.predict_proba(X_scaled)[:, 1])]:
        tn, fp, fn, tp = confusion_matrix(y_clf, preds).ravel()
        clf_rows.append([name, method, round(accuracy_score(y_clf, preds), 4), round(precision_score(y_clf, preds), 4),
                         round(recall_score(y_clf, preds), 4), round(tn / (tn + fp), 4),
                         round(f1_score(y_clf, preds), 4), round(roc_auc_score(y_clf, score), 4)])
    matrices[name] = confusion_matrix(y_clf, clf_preds)

    reg_preds = rf_reg.predict(X_scaled)
    reg_rows.append([name,
                     round(np.sqrt(mean_squared_error(y_reg, X["AQI"])), 2),      # baseline: tomorrow = today
                     round(mean_absolute_error(y_reg, reg_preds), 2),
                     round(np.sqrt(mean_squared_error(y_reg, reg_preds)), 2),
                     round(r2_score(y_reg, reg_preds), 4)])

clf_df = pd.DataFrame(clf_rows, columns=["Test Set", "Method", "Accuracy", "Precision", "Recall",
                                         "Specificity", "F1", "AUC"])
print(f"Final model: {final_name}")
print(clf_df.to_string(index=False))

print("\n" + "="*25, "Regression: Next-Day AQI (Random Forest)", "="*25)
reg_df = pd.DataFrame(reg_rows, columns=["Test Set", "Baseline RMSE", "RF MAE", "RF RMSE", "RF R2"])
print(reg_df.to_string(index=False))

# ------------------------------------------------------------------------------
# 8. GRAPHS
# ------------------------------------------------------------------------------
names = list(tests)
short = [n.split(" (")[0] for n in names]

# AQI distribution and class balance of the three datasets
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for (name, raw, ready, *_), label in zip(datasets, short):
    axes[0].hist(ready["AQI"], bins=50, range=(0, 500), density=True, histtype="step", linewidth=1.8, label=label)
axes[0].axvline(100, color="k", linestyle="--")
axes[0].set_xlabel("AQI"); axes[0].set_ylabel("Share of days"); axes[0].set_title("AQI distribution (dashed line: 100)")
axes[0].legend()
unhealthy = [ready["Unhealthy Next Day"].mean() * 100 for _, _, ready, *_ in datasets]
axes[1].bar(short, unhealthy)
for i, v in enumerate(unhealthy):
    axes[1].text(i, v + 1, f"{v:.1f}%", ha="center")
axes[1].set_ylim(0, 100); axes[1].set_ylabel("% of days"); axes[1].set_title("Class balance: unhealthy next day")
plt.tight_layout(); plt.show()

# Confusion matrices of the final model on each test set
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (name, cm), label in zip(axes, matrices.items(), short):
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Healthy", "Unhealthy"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Healthy", "Unhealthy"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(label)
plt.suptitle("Confusion matrices (final model)"); plt.tight_layout(); plt.show()

# Baseline vs final model on each test set
x = np.arange(len(names))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(x - 0.2, clf_df[clf_df["Method"] == "Baseline rule (today>100)"]["F1"], 0.4, label="Baseline rule")
axes[0].bar(x + 0.2, clf_df[clf_df["Method"] == "Final model"]["F1"], 0.4, label="Final model")
axes[0].set_xticks(x); axes[0].set_xticklabels(short); axes[0].set_ylim(0.5, 1)
axes[0].set_ylabel("F1"); axes[0].set_title("F1 on each test set"); axes[0].legend(loc="lower left")
axes[1].bar(x - 0.2, reg_df["Baseline RMSE"], 0.4, label="Baseline (tomorrow = today)")
axes[1].bar(x + 0.2, reg_df["RF RMSE"], 0.4, label="Random Forest")
axes[1].set_xticks(x); axes[1].set_xticklabels(short)
axes[1].set_ylabel("RMSE (AQI points)"); axes[1].set_title("Next-day AQI error"); axes[1].legend(loc="upper left")
plt.tight_layout(); plt.show()

print("\nCross-Dataset Validation using Saved Models Completed Successfully.")
