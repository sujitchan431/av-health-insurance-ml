<div align="center">

# 🏥 Health Insurance Classification — First ML Model

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Binary health classification ML pipeline — predicts Healthy vs Unhealthy from clinical and lifestyle features using 4 model types.

**🎓 Part of the [Analytics Vidhya GenAI Pinnacle Plus Program](https://www.analyticsvidhya.com/)**

</div>

---

## 📋 Overview

Complete end-to-end supervised ML pipeline on Anova Insurance healthcare data. Handles dirty data (negative ages, impossible sleep hours), engineers 6 domain features, trains 4 classifier variants, and selects the best model by ROC-AUC.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| ML | scikit-learn (LR, DT, RF, GB) |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model Persistence | joblib |

---

## 📁 Project Structure

```
3rd building first ml model/
├── health_insurance_model.py   ← Full pipeline (292 lines)
├── iOnFZ4UzSm2logfWqmyf_Healthcare_Data_Preprocessed_FIXED.csv
├── best_model.pkl              ← Saved best model
├── eda_distributions.png       ← EDA plots
├── model_evaluation.png        ← ROC curves + confusion matrix
├── feature_importance.png      ← Top-15 features
└── README.md
```

---

## 🚀 Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
python health_insurance_model.py
```

---

## 🔧 Data Cleaning

| Issue | Fix |
|-------|-----|
| Boolean columns (True/False) | Map to 1/0 |
| Negative `Age` values | `abs()` |
| `Sleep_Hours > 24` | Clip to 24 |
| `Exercise_Hours > 16` | Clip to 16 |
| Missing values | Median imputation |

---

## ⚙️ Feature Engineering (6 new features)

| Feature | Logic |
|---------|-------|
| `High_BMI` | BMI ≥ 25 |
| `Hypertension` | Blood_Pressure ≥ 130 |
| `High_Cholesterol` | Cholesterol ≥ 200 |
| `High_Glucose` | Glucose_Level ≥ 100 |
| `Risk_Score` | Composite lifestyle risk sum |
| `Sedentary_Stressed` | Low activity + high stress |

---

## 📊 Models Trained

| Model | Pipeline |
|-------|---------|
| Logistic Regression | Imputer → Scaler → LR |
| Decision Tree | Imputer → DT (max_depth=8) |
| Random Forest | Imputer → RF (200 trees) |
| Gradient Boosting | Imputer → GB (200 trees, lr=0.05) |

Evaluated with 5-fold stratified CV on Accuracy, Precision, Recall, F1, ROC-AUC.

---

## 💡 Key Learnings

- Data quality issues in real medical datasets and how to fix them systematically
- Domain-driven feature engineering (BMI categories, hypertension flags, risk scores)
- scikit-learn Pipeline API for clean preprocessing + model chaining
- Stratified cross-validation to handle class imbalance
- Model comparison with multiple metrics beyond accuracy

---

## 🎓 Program Context

This project is **Assignment 3** of the **Analytics Vidhya GenAI Pinnacle Plus Program** — first hands-on ML classification project.

---

## 📄 License

MIT © 2026 [sujitchan431](https://github.com/sujitchan431)
