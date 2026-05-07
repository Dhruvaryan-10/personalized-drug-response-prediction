import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb
from sklearn.model_selection import train_test_split


def train_lightgbm():

    print("Loading dataset...")
    df = pd.read_csv("data/processed/ml_dataset.csv")

    X = df.drop(columns=["ln_ic50"])
    y = df["ln_ic50"]

    print("Feature shape:", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=31
    )

    print("Training LightGBM...")
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n📊 Results:")
    print("RMSE:", rmse)
    print("R2 score:", r2)

    joblib.dump(model, "models/lightgbm_model.pkl")
    print("✅ LightGBM model saved!")


if __name__ == "__main__":
    train_lightgbm()