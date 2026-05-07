import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import learning_curve

# Load data
df = pd.read_csv("data/processed/ml_dataset.csv")

X = df.drop(columns=["ln_ic50"])
y = df["ln_ic50"]

# Load selected features
selected_features = joblib.load("models/selected_features.pkl")
X = X[selected_features]

# Load model
model = joblib.load("models/regression_model.pkl")

# Train-test split (same as before)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Predictions
y_pred = model.predict(X_test)

# =========================
# 1. Predicted vs Actual
# =========================
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual IC50")
plt.ylabel("Predicted IC50")
plt.title("Predicted vs Actual")
plt.savefig("results/pred_vs_actual.png")
plt.close()

# =========================
# 2. Residual Plot
# =========================
residuals = y_test - y_pred

plt.figure()
plt.scatter(y_pred, residuals, alpha=0.5)
plt.axhline(0, color='red')
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.savefig("results/residual_plot.png")
plt.close()

# =========================
# 3. Error Distribution
# =========================
plt.figure()
plt.hist(residuals, bins=30)
plt.title("Error Distribution")
plt.savefig("results/error_distribution.png")
plt.close()

# =========================
# 4. RMSE Plot
# =========================
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

plt.figure()
plt.bar(["RMSE"], [rmse])
plt.title("RMSE")
plt.savefig("results/rmse_plot.png")
plt.close()

# =========================
# 5. Feature Importance
# =========================
importances = model.feature_importances_

plt.figure(figsize=(10,6))
plt.bar(range(20), np.sort(importances)[-20:])
plt.title("Top 20 Feature Importance")
plt.savefig("results/feature_importance.png")
plt.close()

# =========================
# 6. Learning Curve
# =========================
train_sizes, train_scores, test_scores = learning_curve(
    model, X, y, cv=5, scoring='r2'
)

plt.figure()
plt.plot(train_sizes, train_scores.mean(axis=1), label="Train")
plt.plot(train_sizes, test_scores.mean(axis=1), label="Validation")
plt.legend()
plt.title("Learning Curve")
plt.savefig("results/learning_curve.png")
plt.close()

print("✅ All updated plots generated!")