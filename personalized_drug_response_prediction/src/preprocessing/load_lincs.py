import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from cmapPy.pandasGEXpress.parse import parse
from config.config import LINCS_GCTX_PATH


def load_lincs_expression():

    gct = parse(LINCS_GCTX_PATH)

    expression = gct.data_df
    metadata = gct.col_metadata_df

    return expression, metadata


if __name__ == "__main__":

    expr, meta = load_lincs_expression()

    print("Expression shape:", expr.shape)
    print("Metadata shape:", meta.shape)