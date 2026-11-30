
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "outputs" / "integrated"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["distCode", "shopNo"]

# Load FPS location dataset
locations = pd.read_csv(
    DATA_DIR / "fps_locations" / "fps_locations.csv.csv"
)

location_columns = [
    "address",
    "longitude",
    "latitude",
    "fpsStatus",
    "fpsType",
    "dateTime"
]

locations = locations[KEYS + location_columns]

if locations.duplicated(subset=KEYS).any():
    raise ValueError("Duplicate shop locations found!")

integrated_years = []

for year in [2023, 2024, 2025]:

    print("\n" + "=" * 55)
    print(f"INTEGRATING DATA FOR {year}")
    print("=" * 55)

    transaction_file = (
        DATA_DIR / "transactions" /
        f"transactions_{year}.csv.csv"
    )

    card_file = (
        DATA_DIR / "card_status" /
        f"card_status_{year}.csv.csv"
    )

    transactions = pd.read_csv(transaction_file)
    cards = pd.read_csv(card_file)

    # Preserve the original month information separately
    transactions = transactions.rename(
        columns={"month": "transactionMonth"}
    )

    cards = cards.rename(
        columns={"month": "cardStatusMonth"}
    )

    # Remove repeated descriptive columns from card dataset
    excluded_columns = [
        "distName",
        "officeCode",
        "officeName",
        "year"
    ]

    card_columns = [
        col for col in cards.columns
        if col not in KEYS + excluded_columns
    ]

    cards = cards[KEYS + card_columns]

    # Check unique shop records
    if transactions.duplicated(subset=KEYS).any():
        raise ValueError(
            f"Duplicate transaction shops found in {year}"
        )

    if cards.duplicated(subset=KEYS).any():
        raise ValueError(
            f"Duplicate card status shops found in {year}"
        )

    # Merge transactions with card status
    merged = pd.merge(
        transactions,
        cards,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    # Add location information
    merged = pd.merge(
        merged,
        locations,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    # Check matching
    card_matches = merged["cardStatusMonth"].notna().sum()
    location_matches = merged["latitude"].notna().sum()

    print("Transaction records:", len(transactions))
    print("Card status matches:", card_matches)
    print("Location matches:", location_matches)
    print("Final integrated records:", len(merged))
    print("Final columns:", len(merged.columns))

    # Save yearly integrated dataset
    output_file = OUTPUT_DIR / f"pds_integrated_{year}.csv"

    merged.to_csv(output_file, index=False)

    print("Saved:", output_file)

    integrated_years.append(merged)

# Combine all three years
final_data = pd.concat(
    integrated_years,
    ignore_index=True
)

final_file = OUTPUT_DIR / "telangana_pds_integrated_2023_2025.csv"

final_data.to_csv(final_file, index=False)

print("\n" + "=" * 55)
print("DATA INTEGRATION COMPLETED!")
print("=" * 55)

print("Total integrated records:", len(final_data))
print("Total columns:", len(final_data.columns))
print("Final file:", final_file)
