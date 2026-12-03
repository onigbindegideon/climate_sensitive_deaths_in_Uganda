# 🌍 Predicting Climate-Sensitive Mortality in Uganda Using Earth Observation & Machine Learning

![Python](https://shields.io)
![LightGBM](https://shields.io)
![Google Earth Engine](https://shields.io)
![SHAP](https://shields.io)
![Test ROC-AUC](https://shields.io)

An end-to-end, interpretable machine learning pipeline that predicts **climate-sensitive mortality** across Uganda (N = 3,146) by fusing individual demographic and geospatial mortality records with multi-week satellite climate, vegetation, and terrain indicators extracted from **Google Earth Engine (GEE)**.

---

## 📌 Overview & Motivation
Climate-sensitive health outcomes in East Africa—including malaria, acute diarrheal diseases, and respiratory infections—rarely occur from isolated single-day weather anomalies. Instead, mortality risk is shaped by **cumulative and lagged environmental exposure windows** (such as mosquito breeding cycles 2–4 weeks after heavy rainfall or water contamination during dry-to-wet seasonal transitions).

This project links geolocated mortality records (`latitude`, `longitude`, and `deathdate`) to 7-, 30-, and 90-day pre-death satellite observations to improve mortality classification and uncover key epidemiological drivers.

---

## 🛰️ Satellite Data Extraction (Google Earth Engine)
Using the **Google Earth Engine Python API (`earthengine-api`)**, 16 environmental and terrain features were extracted strictly **prior to each recorded `deathdate`** to prevent temporal data leakage:

| Dataset | GEE Asset ID | Resolution | Extracted Features |
| :--- | :--- | :---: | :--- |
| **CHIRPS Daily** | `UCSB-CHG/CHIRPS/DAILY` | ~5.5 km | `rain_sum_7d`, `rain_sum_30d`, `rain_sum_90d`, `rain_days_30d`, `max_daily_rain_30d` |
| **ERA5-Land Daily** | `ECMWF/ERA5_LAND/DAILY_AGGR` | ~11 km | `tavg_7d`, `tavg_30d`, `tavg_90d`, `tmin_30d`, `tmax_30d`, `hot_days_30d`, `temp_range_mean_30d` |
| **MODIS Vegetation** | `MODIS/061/MOD13Q1` | 250 m | `ndvi_30d`, `ndvi_90d` (16-day composite median NDVI) |
| **SRTM Terrain** | `USGS/SRTMGL1_003` | 30 m | `elevation`, `slope` |

---

## ⚙️ Methodology
1. **Exploratory Data Analysis (EDA):** Evaluated class distribution (65.1% climate-sensitive vs. 34.9% non-climate-sensitive), seasonal mortality patterns across Uganda's bimodal rainy seasons (March–May and September–November), and temperature-precipitation interaction regimes.
2. **Feature Engineering:** Created pediatric/elderly risk indicators (`is_infant`, `is_under5`, `is_elderly`), regional weather anomalies, and diurnal temperature ranges alongside leak-free `TargetEncoder` preprocessing inside scikit-learn pipelines.
3. **Model Benchmarking:** Compared Logistic Regression, Support Vector Machines (RBF SVM), K-Nearest Neighbors (KNN), Random Forest, XGBoost, HistGradientBoosting, and LightGBM using 5-fold stratified cross-validation.
4. **SHAP Pruning & Threshold Optimization:** Removed zero-impact predictors via **SHapley Additive exPlanations (SHAP)**, tuned LightGBM hyperparameters with `RandomizedSearchCV`, and calibrated the probability decision threshold (`0.63`) on out-of-fold predictions to balance sensitivity and specificity across both classes.

---

## 📊 Experimental Results

### Model Progression (5-Fold Stratified Cross-Validation)

| Iteration | Model | 5-Fold CV ROC-AUC | Key Update |
| :--- | :--- | :---: | :--- |
| Baseline 1 | Logistic Regression | `0.7505` | Raw demographic & daily weather features |
| Baseline 2 | Random Forest | `0.7520` | Raw demographic & daily weather features |
| Baseline 3 | LightGBM | `0.7757` | Raw demographic & daily weather features |
| + Feature Eng. | Regularized LightGBM | `0.7789 ± 0.0168` | Added seasonal, demographic & weather interactions |
| + GEE Satellite | Enriched LightGBM | `0.7870 ± 0.0120` | Added 16 lagged CHIRPS, ERA5, MODIS & SRTM features |
| **Final Tuned** | **Pruned & Tuned LightGBM** | **`0.7936 ± 0.0121`** | **Top 20 SHAP-selected features + hyperparameter tuning** |

### Held-Out Test Set Performance (n = 630, Threshold = `0.63`)

| Metric | Score |
| :--- | :---: |
| **Test ROC-AUC** | **`0.8020`** |
| **Balanced Accuracy** | **`73.60%`** |
| **Macro F1-Score** | **`0.7319`** |
| **Overall Accuracy** | **`75.24%`** |
| **Climate-Sensitive Deaths (Class 1)** | `0.82` Precision \| `0.79` Recall \| `0.81` F1-Score |
| **Non-Climate Deaths (Class 0)** | `0.64` Precision \| `0.68` Recall \| `0.66` F1-Score |

---

## 🔍 Key Epidemiological Insights (SHAP Analysis)
* **Pediatric Vulnerability (`age`, `is_under5`):** Infants (`age == 0`, representing 25% of records) and children under 5 are the strongest predictors of climate-sensitive mortality.
* **Lagged Rainfall Dynamics (`rain_sum_90d`, `max_daily_rain_30d`):** 90-day rainfall deficits and 30-day storm peaks strongly drive mortality risk, capturing water scarcity, sanitation stress, and post-rain vector breeding windows.
* **Thermal & Vegetation Conditions (`min_temperature`, `tavg_90d`, `ndvi_90d`):** Moderate tropical nighttime temperatures and elevated vegetation greenness (NDVI) increase predicted risk, aligning with optimal *Anopheles* mosquito survival and malaria transmission habitats.

---

## 📁 Repository Structure

```text
uganda-climate-mortality-ml/
├── data/
│   └── README.md                          # Data schema & GEE extraction notes
├── notebooks/
│   ├── 01_eda_and_baseline_models.ipynb
│   ├── 02_gee_satellite_extraction.ipynb
│   └── 03_feature_engineering_shap_tuning.ipynb
├── models/
│   └── uganda_climate_mortality_final_lgbm.pkl
├── figures/
│   ├── shap_summary_enriched.png
│   └── final_model_evaluation_063.png
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started


### 1. Clone & Install Dependencies
```bash
git clone https://github.com
cd uganda-climate-mortality-ml
pip install -r requirements.txt
```

### 2. Run Inference Using the Saved Model
```python
import joblib
import pandas as pd

# Load saved pipeline and optimal threshold (0.63)
artifact = joblib.load('models/uganda_climate_mortality_final_lgbm.pkl')
model = artifact['model']
threshold = artifact['threshold']
features = artifact['features']

# Predict on new records (X_new must contain the 20 retained columns)
probs = model.predict_proba(X_new[features])[:, 1]
predictions = (probs >= threshold).astype(int)
```

---

## 📜 License
This project is released for academic and public health research purposes.

## 📈 Key Visual Results

### 1. Model Performance Progression (Baseline → GEE Satellite Enrichment → Tuned)
![Model Performance Progression](figures/04_model_progression_auc.png)

### 2. Held-Out Test Evaluation (ROC Curve & Confusion Matrix at Threshold = 0.63)
![ROC Curve and Confusion Matrix](figures/02_roc_and_confusion_matrix.png)

### 3. SHAP Feature Importance & Epidemiological Drivers
![SHAP Summary Plot](figures/01_shap_summary_plot.png)

### 4. Seasonal Rainfall, Temperature & Mortality Trends in Uganda
![Monthly Climate and Mortality Trends](figures/03_monthly_climate_mortality_trends.png)
