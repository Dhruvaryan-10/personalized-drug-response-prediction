import shap
import joblib
import pandas as pd


def explain():

    model = joblib.load("models/lightgbm_model.pkl")
    X = pd.read_csv("data/processed/expression_features.csv")

    explainer = shap.Explainer(model)
    shap_values = explainer(X[:100])

    shap.plots.bar(shap_values)


if __name__ == "__main__":
    explain()