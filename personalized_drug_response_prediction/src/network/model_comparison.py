import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split, learning_curve, cross_val_score
from sklearn.model_selection import train_test_split

# =========================
# LOAD DATASET
# =========================
# =========================
# LOAD DATASET
# =========================
data = pd.read_csv("data/processed/ml_dataset.csv")

print("Columns:", data.columns)

# =========================
# TARGET + FEATURES
# =========================
X = data.drop("ln_ic50", axis=1)
y = data["ln_ic50"]

# =========================
# TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("models/lightgbm_model.pkl")

# =========================
# PREDICTIONS
# =========================
y_pred = model.predict(X_test)

# =========================
# 1. MODEL COMPARISON
# =========================
models = ['Random Forest', 'Neural Net', 'TabNet', 'LightGBM']
r2_scores = [0.42, 0.38, 0.22, r2_score(y_test, y_pred)]
rmse_scores = [2.20, 2.45, 2.80, np.sqrt(mean_squared_error(y_test, y_pred))]

plt.figure()
plt.bar(models, r2_scores)
plt.title("Model Comparison (R²)")
plt.xlabel("Models")
plt.ylabel("R² Score")
plt.savefig("model_comparison.png")
plt.close()

plt.figure()
plt.bar(models, rmse_scores)
plt.title("RMSE Comparison")
plt.xlabel("Models")
plt.ylabel("RMSE")
plt.savefig("rmse_plot.png")
plt.close()

# =========================
# 2. PREDICTED vs ACTUAL
# =========================
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual IC50")
plt.ylabel("Predicted IC50")
plt.title("Predicted vs Actual")
plt.savefig("pred_vs_actual.png")
plt.close()

# =========================
# 3. RESIDUAL PLOT
# =========================
residuals = y_test - y_pred

plt.figure()
plt.scatter(y_pred, residuals)
plt.axhline(0)
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.savefig("residual_plot.png")
plt.close()

# =========================
# 4. ERROR DISTRIBUTION
# =========================
plt.figure()
plt.hist(residuals, bins=20)
plt.xlabel("Error")
plt.ylabel("Frequency")
plt.title("Error Distribution")
plt.savefig("error_distribution.png")
plt.close()

# =========================
# 5. FEATURE IMPORTANCE (LightGBM)
# =========================
if hasattr(model, "feature_importances_"):
    importance = model.feature_importances_
    indices = np.argsort(importance)[-20:]

    plt.figure()
    plt.barh(range(len(indices)), importance[indices])
    plt.yticks(range(len(indices)), indices)
    plt.title("Top Feature Importance")
    plt.savefig("feature_importance.png")
    plt.close()

# =========================
# 6. LEARNING CURVE
# =========================
train_sizes, train_scores, test_scores = learning_curve(
    model, X_train, y_train, cv=5)

plt.figure()
plt.plot(train_sizes, train_scores.mean(axis=1), label="Train")
plt.plot(train_sizes, test_scores.mean(axis=1), label="Validation")
plt.legend()
plt.xlabel("Training Size")
plt.ylabel("Score")
plt.title("Learning Curve")
plt.savefig("learning_curve.png")
plt.close()

# =========================
# 7. CROSS VALIDATION SCORES
# =========================
cv_scores = cross_val_score(model, X_train, y_train, cv=5)

plt.figure()
plt.plot(cv_scores, marker='o')
plt.xlabel("Fold")
plt.ylabel("R² Score")
plt.title("Cross Validation Scores")
plt.savefig("cv_scores.png")
plt.close()

# =========================
# 8. CORRELATION HEATMAP
# =========================
X_subset = X_train[:, :20] if isinstance(X_train, np.ndarray) else X_train.iloc[:, :20]

plt.figure()
sns.heatmap(np.corrcoef(X_subset.T))
plt.title("Feature Correlation Heatmap")
plt.savefig("heatmap.png")
plt.close()

# =========================
# 9. SHAP SUMMARY PLOT
# =========================
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train)

shap.summary_plot(shap_values, X_train, show=False)
plt.savefig("shap_summary.png")
plt.close()

print("✅ All advanced graphs generated successfully!")