import pandas as pd
from src.models.predict import predict


def recommend():

    print("Running full pipeline...")

    preds = predict("data/processed/expression_features.csv")

    meta = pd.read_csv("data/processed/lincs_gdsc_matched.csv")
    meta = meta.iloc[:len(preds)]

    results = pd.DataFrame({
        "Drug": meta["cmap_name"],
        "Cell Line": meta["cell_line"],
        "Predicted IC50": preds
    })

    results = results.sort_values(by="Predicted IC50")

    print("\n🏆 Top 3 Recommended Drugs:")
    print(results.head(3))

    print("Predictions:", len(preds))
    print("Metadata:", len(meta))

    return results

if __name__ == "__main__":
    recommend()