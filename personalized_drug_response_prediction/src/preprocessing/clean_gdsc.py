import pandas as pd


def clean_gdsc():

    file_path = "data/raw/gdsc/GDSC2_fitted_dose_response_27Oct23.xlsx"

    df = pd.read_excel(file_path)

    print("Original dataset shape:", df.shape)

    # Keep important columns
    gdsc = df[["DRUG_NAME", "CELL_LINE_NAME", "LN_IC50"]]

    # Remove missing values
    gdsc = gdsc.dropna()

    # Normalize text
    gdsc["drug"] = gdsc["DRUG_NAME"].str.lower().str.strip()
    gdsc["cell_line"] = gdsc["CELL_LINE_NAME"].str.upper().str.strip()

    gdsc["ln_ic50"] = gdsc["LN_IC50"]

    gdsc = gdsc[["drug", "cell_line", "ln_ic50"]]

    print("Cleaned dataset shape:", gdsc.shape)

    print(gdsc.head())

    # Save processed dataset
    gdsc.to_csv("data/processed/gdsc_clean.csv", index=False)

    print("Saved cleaned dataset.")


if __name__ == "__main__":
    clean_gdsc()