import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
from cmapPy.pandasGEXpress.parse import parse
from config.config import LINCS_GCTX_PATH


def extract_expression():

    print("Loading matched dataset...")
    matched = pd.read_csv("data/processed/lincs_gdsc_matched.csv")

    sig_ids = matched["sig_id"].tolist()

    print("Matched experiments:", len(sig_ids))

    print("Loading LINCS expression matrix...")
    gct = parse(LINCS_GCTX_PATH)

    expr = gct.data_df

    print("Expression matrix shape:", expr.shape)

    # Keep only sig_ids that exist in expression matrix
    valid_ids = [s for s in sig_ids if s in expr.columns]

    print("Valid experiments found:", len(valid_ids))

    # Filter matched dataset accordingly
    matched = matched[matched["sig_id"].isin(valid_ids)]

    # Extract expression subset
    expr_subset = expr[valid_ids]

    print("Subset expression shape:", expr_subset.shape)

    # Transpose for ML
    expr_subset = expr_subset.T

    print("ML feature matrix shape:", expr_subset.shape)

    # Save results
    expr_subset.to_csv("data/processed/expression_features.csv", index=False)
    matched.to_csv("data/processed/final_labels.csv", index=False)

    print("Saved expression features and labels.")


if __name__ == "__main__":
    extract_expression()