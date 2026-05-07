import pandas as pd


def build_dataset():

    print("Loading features...")
    X = pd.read_csv("data/processed/expression_features.csv")

    print("Loading labels...")
    y = pd.read_csv("data/processed/final_labels.csv")

    print("Feature matrix:", X.shape)
    print("Labels:", y.shape)

    # Add IC50 column to feature dataset
    X["ln_ic50"] = y["ln_ic50"]

    print("Final ML dataset:", X.shape)

    X.to_csv("data/processed/ml_dataset.csv", index=False)

    print("Saved ML dataset.")


if __name__ == "__main__":
    build_dataset()