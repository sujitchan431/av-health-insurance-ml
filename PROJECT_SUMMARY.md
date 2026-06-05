# 3rd Assignment — Building First ML Model (Health Insurance Classification)

## Project Overview

Binary health classification ML pipeline on **Anova Insurance healthcare dataset**. Predicts whether a patient is "Healthy" (0) or "Unhealthy" (1) using clinical and lifestyle features. Trains, compares, and saves 4 classifiers with full evaluation.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Framework | scikit-learn |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model Persistence | joblib |
| Language | Python 3.x |

## File Structure

```
3rd building first ml model/
├── health_insurance_model.py                          ← Main ML pipeline (292 lines)
├── iOnFZ4UzSm2logfWqmyf_Healthcare_Data_Preprocessed_FIXED.csv  ← Dataset
├── best_model.pkl                                     ← Saved best model
├── eda_distributions.png                              ← EDA plots (10 features + target)
├── model_evaluation.png                               ← Confusion matrix + ROC + comparison
├── feature_importance.png                             ← Top 15 feature importances
└── Assignment/                                        ← Submitted copy (same files)
```

## Pipeline Steps

```
Load CSV → EDA Plots → Data Cleaning → Feature Engineering → Train/Test Split
    → 4 Model Pipelines → 5-Fold CV → Evaluation → Best Model → Save .pkl
```

## Data Cleaning

- Boolean columns (True/False → 1/0)
- Negative `Age` values → `abs()`
- `Sleep_Hours > 24` → clipped to 24
- `Exercise_Hours > 16` → clipped to 16
- Median imputation for missing values

## Feature Engineering (6 new features)

| Feature | Logic |
|---------|-------|
| `High_BMI` | BMI ≥ 25 |
| `Hypertension` | Blood_Pressure ≥ 130 |
| `High_Cholesterol` | Cholesterol ≥ 200 |
| `High_Glucose` | Glucose_Level ≥ 100 |
| `Risk_Score` | Sum of Smoking + Alcohol + MedicalHistory + MentalHealth + (2-PhysicalActivity) + (2-Diet) |
| `Sedentary_Stressed` | PhysicalActivity==0 AND Stress_Level > 5 |

## Models Trained

| Model | Pipeline |
|-------|---------|
| Logistic Regression | Imputer → Scaler → LR (C=1.0, max_iter=1000) |
| Decision Tree | Imputer → DT (max_depth=8) |
| Random Forest | Imputer → RF (200 trees, max_depth=10) |
| Gradient Boosting | Imputer → GB (200 trees, lr=0.05, max_depth=5) |

## Evaluation Metrics

Per model: CV-AUC (5-fold), Accuracy, Precision, Recall, F1, ROC-AUC

Visualizations:
- EDA: 10 feature histograms + target distribution
- Confusion matrix (best model)
- ROC curves (all 4 models)
- Model comparison bar chart
- Top-15 feature importance

## Work Completed

- [x] Full data cleaning pipeline with documented fixes
- [x] 6 engineered features
- [x] 4 model pipelines with scikit-learn Pipeline API
- [x] 5-fold stratified cross-validation
- [x] Comprehensive evaluation (5 metrics per model)
- [x] 3 visualization outputs (EDA, evaluation, feature importance)
- [x] Best model serialized as `best_model.pkl`
- [x] Assignment subfolder with submitted version

## Complexity

**Medium** — Standard supervised classification pipeline. Notable: proper pipeline encapsulation, data quality fixes, custom feature engineering, multi-model comparison.
