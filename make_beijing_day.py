# ==============================================================================
# MAKE beijing_day.csv FROM THE UCI BEIJING DATASET (run once, on your computer)
# Input : the 12 PRSA_Data_*.csv files from the UCI "Beijing Multi-Site Air Quality" zip
# Output: beijing_day.csv, one row per station per day, with the Indian AQI
# ==============================================================================

import glob
import numpy as np
import pandas as pd

# 1. Load the hourly data of all 12 stations
files = glob.glob("PRSA_Data_20130301-20170228/PRSA_Data_*.csv")
df = pd.concat([pd.read_csv(f) for f in files])
df["Date"] = pd.to_datetime(df[["year", "month", "day"]])
df["CO"] = df["CO"] / 1000                     # ug/m3 -> mg/m3, the unit used in city_day.csv
df = df.sort_values(["station", "Date", "hour"]).reset_index(drop=True)

# 2. Indian AQI (CPCB): each pollutant gets a sub-index from these breakpoints, AQI = the highest one
aqi_levels = [0, 50, 100, 200, 300, 400, 500]
breakpoints = {
    "PM2.5": [0, 30, 60, 90, 120, 250, 380],
    "PM10":  [0, 50, 100, 250, 350, 430, 510],
    "NO2":   [0, 40, 80, 180, 280, 400, 520],
    "SO2":   [0, 40, 80, 380, 800, 1600, 2000],
    "CO":    [0, 1, 2, 10, 17, 34, 51],
    "O3":    [0, 50, 100, 168, 208, 748, 1000],
}

# CPCB uses 24-hour averages for PM2.5, PM10, NO2, SO2 and the 8-hour maximum for CO and O3
sub_index = pd.DataFrame()
for p in ["PM2.5", "PM10", "NO2", "SO2"]:
    avg = df.groupby("station")[p].transform(lambda s: s.rolling(24, min_periods=16).mean())
    sub_index[p] = np.interp(avg, breakpoints[p], aqi_levels)
    sub_index.loc[avg.isna(), p] = np.nan
for p in ["CO", "O3"]:
    mx = df.groupby("station")[p].transform(lambda s: s.rolling(8, min_periods=1).max())
    sub_index[p] = np.interp(mx, breakpoints[p], aqi_levels)
    sub_index.loc[mx.isna(), p] = np.nan

# AQI needs at least 3 pollutants, one of them PM2.5 or PM10
enough = (sub_index.notna().sum(axis=1) >= 3) & sub_index[["PM2.5", "PM10"]].notna().any(axis=1)
df["AQI"] = sub_index.max(axis=1).where(enough)

# 3. One row per station per day, like city_day.csv
pollutants = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
daily = df.groupby(["station", "Date"])[pollutants + ["AQI"]].mean().round(2).reset_index()
daily["AQI"] = daily["AQI"].round()
daily = daily.rename(columns={"station": "StationId"})

# Beijing does not measure NO and NOx: keep the columns, empty, so the file looks like station_day.csv
daily["NO"] = np.nan
daily["NOx"] = np.nan
daily = daily[["StationId", "Date", "PM2.5", "PM10", "NO", "NO2", "NOx", "SO2", "CO", "O3", "AQI"]]

daily.to_csv("beijing_day.csv", index=False)
print("Saved beijing_day.csv:", daily.shape)
