# =============================================================================
# Anova Insurance - Health Classification Model
# =============================================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import joblib

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
df = pd.read_csv('iOnFZ4UzSm2logfWqmyf_Healthcare_Data_Preprocessed_FIXED.csv')
print("Shape:", df.shape)
print("\nColumn dtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nTarget distribution:\n", df['Target'].value_counts())

# ── 2. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()
num_cols = ['Age', 'BMI', 'Blood_Pressure', 'Cholesterol', 'Glucose_Level',
            'Heart_Rate', 'Sleep_Hours', 'Exercise_Hours', 'Water_Intake', 'Stress_Level']

for i, col in enumerate(num_cols):
    axes[i].hist(df[col].dropna(), bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    axes[i].set_title(col)
    axes[i].set_xlabel(col)

# Target distribution
axes[10].bar(['Healthy (0)', 'Unhealthy (1)'],
             df['Target'].value_counts().sort_index().values,
             color=['#2ecc71', '#e74c3c'])
axes[10].set_title('Target Distribution')

# Correlation placeholder
axes[11].axis('off')
plt.tight_layout()
plt.savefig('eda_distributions.png', dpi=120, bbox_inches='tight')
plt.close()
print("\nSaved: eda_distributions.png")

# ── 3. PREPROCESSING ──────────────────────────────────────────────────────────

# 3a. Fix boolean columns (True/False → 1/0)
bool_cols = ['Diet_Type_Vegan', 'Diet_Type_Vegetarian',
             'Blood_Group_AB', 'Blood_Group_B', 'Blood_Group_O']
for col in bool_cols:
    df[col] = df[col].map({True: 1, False: 0, 'True': 1, 'False': 0}).fillna(0).astype(int)

# 3b. Fix negative Age values (data entry errors → take absolute value)
negative_age_count = (df['Age'] < 0).sum()
print(f"\nNegative Age values found: {negative_age_count}")
df['Age'] = df['Age'].abs()

# 3c. Fix unrealistic Sleep_Hours (> 24 is impossible)
unrealistic_sleep = (df['Sleep_Hours'] > 24).sum()
print(f"Sleep_Hours > 24: {unrealistic_sleep}")
df['Sleep_Hours'] = df['Sleep_Hours'].clip(upper=24)

# 3d. Fix unrealistic Exercise_Hours (> 16 h/day is unrealistic)
df['Exercise_Hours'] = df['Exercise_Hours'].clip(upper=16)

# 3e. Handle numeric Smoking/Alcohol/Diet/MentalHealth/PhysicalActivity/MedicalHistory/Allergies
# These are already ordinal 0-2, treat as numeric

# ── 4. FEATURE ENGINEERING ────────────────────────────────────────────────────

# High BMI flag (BMI >= 25)
df['High_BMI'] = (df['BMI'] >= 25).astype(int)

# Hypertension flag (systolic BP >= 130)
df['Hypertension'] = (df['Blood_Pressure'] >= 130).astype(int)

# High cholesterol flag (>= 200)
df['High_Cholesterol'] = (df['Cholesterol'] >= 200).astype(int)

# High glucose flag (>= 100)
df['High_Glucose'] = (df['Glucose_Level'] >= 100).astype(int)

# Risk score: sum of ordinal risk factors
df['Risk_Score'] = (df['Smoking'] + df['Alcohol'] + df['MedicalHistory'] +
                    df['MentalHealth'] + (2 - df['PhysicalActivity']) +
                    (2 - df['Diet']))

# Low activity + high stress flag
df['Sedentary_Stressed'] = ((df['PhysicalActivity'] == 0) & (df['Stress_Level'] > 5)).astype(int)

print("\nEngineered features added. Final shape:", df.shape)

# ── 5. PREPARE X, y ──────────────────────────────────────────────────────────

TARGET = 'Target'
X = df.drop(columns=[TARGET])
y = df[TARGET]

print(f"\nFeature count: {X.shape[1]}")
print(f"Class balance: {y.value_counts().to_dict()}")

# ── 6. TRAIN/TEST SPLIT ───────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

# ── 7. BUILD PIPELINES ────────────────────────────────────────────────────────

# Impute missing values then scale for linear models
def make_pipeline(clf):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', clf)
    ])

def make_tree_pipeline(clf):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('clf', clf)
    ])

models = {
    'Logistic Regression': make_pipeline(
        LogisticRegression(random_state=42, max_iter=1000, C=1.0)
    ),
    'Decision Tree': make_tree_pipeline(
        DecisionTreeClassifier(max_depth=8, random_state=42)
    ),
    'Random Forest': make_tree_pipeline(
        RandomForestClassifier(n_estimators=200, max_depth=10,
                               random_state=42, n_jobs=-1)
    ),
    'Gradient Boosting': make_tree_pipeline(
        GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                   max_depth=5, random_state=42)
    ),
}

# ── 8. TRAIN & EVALUATE ───────────────────────────────────────────────────────

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n" + "="*65)
print(f"{'Model':<25} {'CV-AUC':>8} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}")
print("="*65)

for name, pipe in models.items():
    # Cross-val AUC
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                scoring='roc_auc', n_jobs=-1)
    # Fit on full train
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)

    results[name] = {
        'pipeline': pipe,
        'cv_auc': cv_scores.mean(),
        'accuracy': acc, 'precision': prec,
        'recall': rec, 'f1': f1, 'auc': auc,
        'y_pred': y_pred, 'y_prob': y_prob
    }
    print(f"{name:<25} {cv_scores.mean():>8.4f} {acc:>6.4f} {prec:>6.4f} {rec:>6.4f} {f1:>6.4f} {auc:>6.4f}")

print("="*65)

# ── 9. BEST MODEL DEEP-DIVE ───────────────────────────────────────────────────

best_name = max(results, key=lambda k: results[k]['auc'])
best = results[best_name]
print(f"\nBest model: {best_name}  (AUC={best['auc']:.4f})")

print("\nClassification Report:")
print(classification_report(y_test, best['y_pred'],
                             target_names=['Healthy', 'Unhealthy']))

# Confusion matrix
cm = confusion_matrix(y_test, best['y_pred'])
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Healthy', 'Unhealthy'],
            yticklabels=['Healthy', 'Unhealthy'])
axes[0].set_title(f'Confusion Matrix\n{best_name}')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# ROC curves for all models
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
    axes[1].plot(fpr, tpr, label=f"{name} (AUC={r['auc']:.3f})")
axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curves')
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)

# Model comparison bar chart
metric_df = pd.DataFrame({
    name: {m: results[name][m] for m in ['accuracy', 'precision', 'recall', 'f1', 'auc']}
    for name in results
}).T
metric_df.plot(kind='bar', ax=axes[2], colormap='Set2', edgecolor='white')
axes[2].set_title('Model Comparison')
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=20, ha='right')
axes[2].set_ylim(0, 1.1)
axes[2].legend(loc='lower right')
axes[2].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=120, bbox_inches='tight')
plt.close()
print("\nSaved: model_evaluation.png")

# ── 10. FEATURE IMPORTANCE ────────────────────────────────────────────────────

# Get imputed feature names from best model
imputer = best['pipeline'].named_steps['imputer']
feature_names = list(X.columns)

# Extract feature importance from the underlying classifier
clf = best['pipeline'].named_steps['clf']

if hasattr(clf, 'feature_importances_'):
    importances = clf.feature_importances_
    fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=fi_df, x='Importance', y='Feature', palette='viridis')
    plt.title(f'Top 15 Feature Importances\n{best_name}')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("\nSaved: feature_importance.png")
    print("\nTop 10 Features:")
    print(fi_df.head(10).to_string(index=False))
elif hasattr(clf, 'coef_'):
    coef = np.abs(clf.coef_[0])
    fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': coef})
    fi_df = fi_df.sort_values('Importance', ascending=False).head(15)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=fi_df, x='Importance', y='Feature', palette='viridis')
    plt.title(f'Top 15 Feature Coefficients (|coef|)\n{best_name}')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("\nSaved: feature_importance.png")

# ── 11. SAVE BEST MODEL ───────────────────────────────────────────────────────

joblib.dump(best['pipeline'], 'best_model.pkl')
print(f"\nModel saved: best_model.pkl")

# ── 12. SUMMARY ───────────────────────────────────────────────────────────────

print("\n" + "="*65)
print("FINAL SUMMARY")
print("="*65)
print(f"Best Model     : {best_name}")
print(f"Test Accuracy  : {best['accuracy']:.4f}")
print(f"Test Precision : {best['precision']:.4f}")
print(f"Test Recall    : {best['recall']:.4f}")
print(f"Test F1-Score  : {best['f1']:.4f}")
print(f"Test ROC-AUC   : {best['auc']:.4f}")
print("="*65)

print("\nDone.")
