import pandas as pd
import numpy as np
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def train_tabnet():

    print("Loading autoencoder features...")

    X = pd.read_csv("data/processed/autoencoder_features.csv").values
    y = pd.read_csv("data/processed/ml_dataset.csv")["ln_ic50"].values.reshape(-1, 1)

    print("Feature shape:", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = TabNetRegressor()

    print("Training TabNet...")

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        max_epochs=50,
        patience=10,
        batch_size=256,
        virtual_batch_size=128
    )

    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n📊 Results:")
    print("RMSE:", rmse)
    print("R2 score:", r2)

    model.save_model("models/tabnet_model")

    print("✅ TabNet model saved!")


if __name__ == "__main__":
    train_tabnet()