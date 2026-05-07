import joblib
import pandas as pd


def predict(data_path):

    print("Loading model...")
    model = joblib.load("models/lightgbm_model.pkl")

    print("Loading features...")
    X = pd.read_csv(data_path)

    preds = model.predict(X)

    return preds

if __name__ == "__main__":
    preds = predict("data/processed/expression_features.csv")
    print("Predictions shape:", len(preds))