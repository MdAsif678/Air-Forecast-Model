# Air Quality Forecasting & Early Warning System

A machine learning project that uses today's pollution readings to predict **whether tomorrow's air will be unhealthy (AQI > 100)** and **tomorrow's exact AQI** for Indian cities.

Air quality apps show today's AQI. This project aims to give a one-day warning, so people, schools and hospitals can prepare before the air turns bad.

## Results

All scores are on a 20% held-out test set (4,408 days).

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Baseline rule (no ML: unhealthy if today's AQI > 100) | 0.8761 | 0.8969 | 0.9398 |
| Logistic Regression | 0.8814 | 0.9004 | 0.9504 |
| k-NN | 0.8736 | 0.8941 | 0.9338 |
| Decision Tree | 0.8505 | 0.8763 | 0.8434 |
| **Random Forest (final)** | **0.8963** | **0.9140** | **0.9619** |
| SVM | 0.8879 | 0.9064 | 0.9509 |
| Gradient Boosting | 0.8934 | 0.9113 | 0.9599 |
| ANN (MLP) | 0.8907 | 0.9089 | 0.9597 |

**Regression (tomorrow's AQI value):**

| Model | MAE | RMSE | R² | Train RMSE |
|---|---|---|---|---|
| Baseline (tomorrow = today) | 25.47 | 41.96 | 0.8222 | 40.65 |
| Linear Regression | 24.11 | 38.02 | 0.8540 | 36.41 |
| k-NN | 23.37 | 36.54 | 0.8652 | 29.00 |
| Decision Tree | 29.75 | 46.67 | 0.7800 | 0.00 |
| **Random Forest (final)** | **20.69** | **32.96** | **0.8903** | 11.96 |
| SVR | 27.60 | 43.26 | 0.8110 | 41.47 |
| Gradient Boosting | 21.80 | 34.48 | 0.8799 | 31.30 |
| ANN (MLP) | 21.45 | 33.78 | 0.8848 | 31.42 |

- **Ablation:** raw pollutants F1 0.9015 → + yesterday's AQI 0.9036 → + extra pollutants and calendar features 0.9140. Feature engineering helped more than hyperparameter tuning, which did not improve test F1.

### Generalization (saved models, no retraining)

| Test set | Rows | Baseline F1 | Random Forest F1 | Baseline RMSE | Random Forest RMSE |
|---|---|---|---|---|---|
| city_day (internal test) | 4,408 | 0.8969 | **0.9140** | 41.96 | **32.96** |
| station_day (India) | 74,402 | 0.9184 | **0.9385** | 47.22 | **36.29** |
| beijing_day (China) | 16,897 | **0.8626** | 0.8576 | 88.65 | **66.72** |

The model generalizes well within India. On Beijing data the AQI-value forecast is still about 25% better than the baseline, but the unhealthy-day warning only matches the simple rule, so it would need retraining on local data.

## Approach

1. **EDA:** missing values, IQR outliers, correlation heatmap. AQI values above 500 are impossible on the CPCB scale and are removed.
2. **Feature engineering:** `Previous AQI` (yesterday's AQI per city), `Month`, `DayOfWeek`, plus PM10, NO, NOx, SO2 and O3. Only consecutive days are kept.
3. **No data leakage:** missing values are filled with training-set medians, and the scaler is fitted on training data only.
4. **Models:** Logistic/Linear Regression, k-NN, Decision Tree, Random Forest, SVM/SVR, Gradient Boosting and an ANN (MLP), compared against the baseline.
5. **Tuning:** GridSearchCV with 5-fold cross-validation on Random Forest, Gradient Boosting and the ANN.
6. **Validation:** the saved model, scaler and medians are reused, unchanged, on station_day and on the Beijing data.

## Datasets

| File | Source | Used for |
|---|---|---|
| `city_day.csv` | [Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india), Kaggle, compiled from CPCB data | Training and internal test |
| `station_day.csv` | Same Kaggle dataset, one row per monitoring station | External test 1 (India) |
| `beijing_day.csv` | [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G), UCI Machine Learning Repository (12 stations, 2013–2017) | External test 2 (China) |

The Beijing data has no AQI column. `make_beijing_day.py` builds `beijing_day.csv` from the 12 hourly `PRSA_Data_*.csv` files: it calculates the Indian AQI with the CPCB breakpoints, converts CO to mg/m³ and averages each station to one row per day. NO and NOx are not measured in Beijing and are filled with the training medians.

All three CSV files are included, so the scripts run straight after cloning.

## How to run

```bash
pip install -r requirements.txt
python aqi_main.py        # EDA, training, comparison, tuning, graphs, ablation; saves the models (.pkl)
python validation_all.py  # tests the saved models on station_day.csv and beijing_day.csv
```

`aqi_main.py` opens each graph in a window; close it to continue.

To rebuild `beijing_day.csv`, download the UCI zip, put the `PRSA_Data_20130301-20170228` folder next to the script and run `python make_beijing_day.py`.

## Files

| File | What it does |
|---|---|
| `aqi_main.py` | Full pipeline on city_day: EDA, preprocessing, all models, comparison graphs (classification and regression), tuning, ablation, saving the models |
| `validation_all.py` | Loads the saved models and tests them on station_day and beijing_day |
| `make_beijing_day.py` | Builds beijing_day.csv from the UCI hourly files |

## Limitations

- No weather data (wind, rain, temperature). Most errors happen when AQI is near 100.
- Random train-test split. A chronological split would test forecasting more strictly.
- station_day comes from the same CPCB network as city_day, so it is a related test. The Beijing test is independent, but its AQI was calculated by us.
- The final model was chosen by test F1.
