
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "outputs" / "integrated"

files = [
    "pds_integrated_2023.csv",
    "pds_integrated_2024.csv",
    "pds_integrated_2025.csv",
    "telangana_pds_integrated_2023_2025.csv"
]

print("\nTELANGANA PDS INTEGRATED DATA VALIDATION")

for filename in files:

    file_path = DATA_DIR / filename

    print("\n" + "=" * 55)
    print("FILE:", filename)
    print("=" * 55)

    if not file_path.exists():
        print("File not found! Run integrate_datasets.py first.")
        continue

    df = pd.read_csv(file_path)

    print("Total Rows:", len(df))
    print("Total Columns:", len(df.columns))

    print(
        "Duplicate shop-year records:",
        df.duplicated(subset=["distCode", "shopNo", "year"]).sum()
    )

    print("\nYear distribution:")
    print(df["year"].value_counts().sort_index())

    print("\nMissing values in important columns:")

    columns = [
        "noOfTrans",
        "totalRcs",
        "riceAfsc",
        "riceFsc",
        "wheat",
        "latitude",
        "longitude"
    ]

    print(df[columns].isnull().sum())

print("\nINTEGRATED DATA VALIDATION COMPLETED!")
