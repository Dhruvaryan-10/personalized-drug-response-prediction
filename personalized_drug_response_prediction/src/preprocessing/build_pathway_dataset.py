import pandas as pd


def build_dataset():

    print("Loading pathway features...")
    X = pd.read_csv("data/processed/pathway_features.csv")

    print("Loading labels...")
    y = pd.read_csv("data/processed/ml_dataset.csv")[["ln_ic50"]]

    df = pd.concat([X, y], axis=1)

    print("Final dataset:", df.shape)

    df.to_csv("data/processed/pathway_dataset.csv", index=False)
    print("Saved pathway dataset.")


if __name__ == "__main__":
    build_dataset()