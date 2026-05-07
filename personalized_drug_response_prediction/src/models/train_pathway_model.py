import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


def train_model():

    print("Loading pathway dataset...")
    df = pd.read_csv("data/processed/pathway_dataset.csv")

    X = df.drop(columns=["ln_ic50"])
    y = df["ln_ic50"]

    print("Feature matrix:", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    print("Training pathway model...")
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("RMSE:", rmse)
    print("R2 score:", r2)

    joblib.dump(model, "models/pathway_model.pkl")
    print("Model saved.")


if __name__ == "__main__":
    train_model()