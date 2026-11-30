
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"

KEYS = ["distCode", "shopNo", "month", "year"]

def inspect_folder(folder):
    folder_path = DATA_DIR / folder

    for file in sorted(folder_path.glob("*.csv")):
        df = pd.read_csv(file)

        print("\n" + "=" * 55)
        print("FILE:", file.name)
        print("=" * 55)

        # Check duplicate records using shop and month keys
        available_keys = [col for col in KEYS if col in df.columns]

        if len(available_keys) == len(KEYS):
            duplicate_count = df.duplicated(
                subset=KEYS
            ).sum()

            print("Duplicate shop-month records:", duplicate_count)

            print("\nYear-wise record counts:")
            print(df.groupby("year").size())

            print("\nMonth-wise record counts:")
            print(df.groupby("month").size().sort_index())

        # Check location data
        if folder == "fps_locations":
            print(
                "\nDuplicate shop locations:",
                df.duplicated(
                    subset=["distCode", "shopNo"]
                ).sum()
            )

            print(
                "\nMissing latitude:",
                df["latitude"].isna().sum()
            )

            print(
                "Missing longitude:",
                df["longitude"].isna().sum()
            )

            print(
                "Missing addresses:",
                df["address"].isna().sum()
            )

print("\nTELANGANA PDS - DATA VALIDATION")

inspect_folder("transactions")
inspect_folder("card_status")
inspect_folder("fps_locations")

print("\nDATA VALIDATION COMPLETED!")
