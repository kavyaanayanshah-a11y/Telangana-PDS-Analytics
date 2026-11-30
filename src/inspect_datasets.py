
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"

folders = [
    "transactions",
    "card_status",
    "fps_locations"
]

print("\n===================================")
print("TELANGANA PDS DATASET INSPECTION")
print("===================================")

for folder in folders:

    folder_path = DATA_DIR / folder
    csv_files = list(folder_path.glob("*.csv"))

    print(f"\n\n========== {folder.upper()} ==========")

    if not csv_files:
        print("No CSV files found!")
        continue

    for file in csv_files:

        print(f"\nFile Name: {file.name}")

        try:
            df = pd.read_csv(file)

            print("Rows:", df.shape[0])
            print("Columns:", df.shape[1])

            print("\nColumn Names:")
            print(df.columns.tolist())

            print("\nFirst 5 Rows:")
            print(df.head())

            print("\nMissing Values:")
            print(df.isnull().sum())

        except Exception as e:
            print("Error reading file:", e)

print("\n\nDataset Inspection Completed!")
