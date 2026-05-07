import pandas as pd


def create_pathway_features():

    df = pd.read_csv("data/processed/expression_features.csv")

    # Split genes into chunks (simulate pathways)
    num_pathways = 100
    genes_per_pathway = len(df.columns) // num_pathways

    pathway_df = pd.DataFrame()

    for i in range(num_pathways):
        start = i * genes_per_pathway
        end = start + genes_per_pathway

        pathway_df[f"pathway_{i}"] = df.iloc[:, start:end].mean(axis=1)

    pathway_df.to_csv("data/processed/pathway_features.csv", index=False)

    print("Pathway features:", pathway_df.shape)


if __name__ == "__main__":
    create_pathway_features()