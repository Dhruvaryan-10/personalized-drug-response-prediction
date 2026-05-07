import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
from config.config import LINCS_SIGINFO_PATH


def match_lincs_gdsc():

    # Load LINCS metadata
    lincs = pd.read_csv(LINCS_SIGINFO_PATH, sep="\t", low_memory=False)

    lincs = lincs[lincs["pert_type"] == "trt_cp"]

    lincs = lincs[["sig_id", "cmap_name", "cell_iname"]]

    lincs["drug"] = lincs["cmap_name"].str.lower()
    lincs["cell_line"] = lincs["cell_iname"].str.upper()

    # Load GDSC cleaned dataset
    gdsc = pd.read_csv("data/processed/gdsc_clean.csv")

    # Merge datasets
    merged = pd.merge(
        lincs,
        gdsc,
        on=["drug", "cell_line"]
    )

    print("Matched experiments:", merged.shape)

    print(merged.head())

    # Save result
    merged.to_csv("data/processed/lincs_gdsc_matched.csv", index=False)

    print("Saved matched dataset.")


if __name__ == "__main__":
    match_lincs_gdsc()