import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import pandas as pd
from config.config import LINCS_SIGINFO_PATH


def load_lincs_metadata():

    meta = pd.read_csv(LINCS_SIGINFO_PATH, sep="\t", low_memory=False)

    print("Total experiments:", meta.shape)

    # Keep only chemical perturbations (drugs)
    drug_meta = meta[meta["pert_type"] == "trt_cp"]

    print("Drug experiments:", drug_meta.shape)

    # Select important columns
    drug_meta = drug_meta[["sig_id", "cmap_name", "cell_iname", "pert_dose", "pert_time"]]

    print(drug_meta.head())

    return drug_meta


if __name__ == "__main__":
    load_lincs_metadata()