import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve
import joblib
import pandas as pd
import os

os.makedirs("results", exist_ok=True)

# =========================
# Load data
# =========================
df = pd.read_csv("data/processed/ml_dataset.csv")

X = df.drop(columns=["ln_ic50"])
y = df["ln_ic50"]

# Load selected features
selected_features = joblib.load("models/selected_features.pkl")
X = X[selected_features]

# Load model
model = joblib.load("models/regression_model.pkl")

# =========================
# Learning Curve
# =========================
train_sizes, train_scores, val_scores = learning_curve(
    model,
    X,
    y,
    cv=5,
    scoring='r2',
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1
)

# Mean scores
train_mean = train_scores.mean(axis=1)
val_mean = val_scores.mean(axis=1)

# =========================
# Plot
# =========================
plt.figure(figsize=(7,6))

plt.plot(train_sizes, train_mean, label="Training Score", marker='o')
plt.plot(train_sizes, val_mean, label="Validation Score", marker='o')

plt.xlabel("Training Size")
plt.ylabel("R² Score")
plt.title("Training vs Validation Performance")

plt.legend()

plt.savefig("results/training_validation_curve.png", bbox_inches='tight')
plt.close()

print("Training vs Validation curve saved!")