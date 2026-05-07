import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import json

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    classification_report
)

from lightgbm import LGBMRegressor, LGBMClassifier


def train_model():

    print("Loading dataset...")
    df = pd.read_csv("data/processed/ml_dataset.csv")

    # =========================
    # Features and target
    # =========================
    X = df.drop(columns=["ln_ic50"])
    y = df["ln_ic50"]

    print("Original Feature matrix:", X.shape)

    # =========================
    # FEATURE SELECTION
    # =========================
    print("\nPerforming model-based feature selection...")

    temp_model = LGBMRegressor(n_estimators=300, random_state=42)
    temp_model.fit(X, y)

    importances = temp_model.feature_importances_

    top_k = 1200
    indices = np.argsort(importances)[-top_k:]

    X = X.iloc[:, indices]
    selected_features = X.columns

    print("After Feature Selection:", X.shape)

    joblib.dump(selected_features, "models/selected_features.pkl")

    # =========================
    # TRAIN-TEST SPLIT
    # =========================
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # =========================
    # REGRESSION MODEL
    # =========================
    print("\nTraining Regression Model...")

    reg_model = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.02,
        max_depth=8,
        num_leaves=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.2,
        reg_lambda=0.2,
        force_col_wise=True,
        random_state=42
    )

    reg_model.fit(
        X_train_reg,
        y_train_reg,
        eval_set=[(X_test_reg, y_test_reg)],
        eval_metric="rmse"
    )

    # =========================
    # PREDICTIONS
    # =========================
    y_pred = reg_model.predict(X_test_reg)

    # =========================
    # METRICS (FINAL)
    # =========================
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred))
    mae = mean_absolute_error(y_test_reg, y_pred)
    r2 = r2_score(y_test_reg, y_pred)

    print("\n📊 Regression Results:")
    print("=" * 40)
    print(f"R2 Score : {r2:.4f}")
    print(f"RMSE     : {rmse:.4f}")
    print(f"MAE      : {mae:.4f}")   # ✅ THIS IS YOUR MAE
    print("=" * 40)

    # =========================
    # CROSS VALIDATION
    # =========================
    cv_scores = cross_val_score(reg_model, X, y, cv=5, scoring='r2')
    print(f"CV R2 Score: {cv_scores.mean():.4f}")

    # =========================
    # SAVE PREDICTIONS
    # =========================
    pred_df = pd.DataFrame({
        "Actual": y_test_reg.values,
        "Predicted": y_pred
    })
    pred_df.to_csv("models/predictions.csv", index=False)

    # =========================
    # SHAP
    # =========================
    print("\nGenerating SHAP explanations...")

    explainer = shap.TreeExplainer(reg_model)

    X_sample = X.iloc[:200]
    shap_values = explainer.shap_values(X_sample)

    shap.summary_plot(shap_values, X_sample, show=False)
    plt.savefig("models/shap_summary.png", bbox_inches='tight')
    plt.close()

    print("SHAP plot saved")

    # =========================
    # FEATURE IMPORTANCE
    # =========================
    importance_df = pd.DataFrame({
        "feature": selected_features,
        "importance": reg_model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    importance_df.to_csv("models/feature_importance.csv", index=False)

    # =========================
    # CLASSIFICATION
    # =========================
    print("\nPreparing Classification Target...")

    threshold = np.percentile(y, 30)
    y_class = (y < threshold).astype(int)

    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )

    print("\nTraining Classification Model...")

    clf_model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        class_weight='balanced',
        force_col_wise=True,
        random_state=42
    )

    clf_model.fit(X_train_clf, y_train_clf)

    y_pred_class = clf_model.predict(X_test_clf)

    acc = accuracy_score(y_test_clf, y_pred_class)

    print("\n📊 Classification Results:")
    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(classification_report(y_test_clf, y_pred_class))

    # =========================
    # SAVE RESULTS
    # =========================
    results = {
        "R2": float(r2),
        "RMSE": float(rmse),
        "MAE": float(mae),   # ✅ SAVED HERE
        "CV_R2": float(cv_scores.mean()),
        "Accuracy": float(acc)
    }

    with open("models/results.json", "w") as f:
        json.dump(results, f, indent=4)

    # =========================
    # SAVE MODELS
    # =========================
    joblib.dump(reg_model, "models/regression_model.pkl")
    joblib.dump(clf_model, "models/classification_model.pkl")

    print("\n✅ Models and results saved successfully!")


if __name__ == "__main__":
    train_model()