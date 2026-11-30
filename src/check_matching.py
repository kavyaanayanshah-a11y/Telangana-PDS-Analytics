
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"

KEYS = ["distCode", "shopNo"]
FULL_KEYS = ["distCode", "shopNo", "month", "year"]

for year in [2023, 2024, 2025]:

    print("\n" + "=" * 55)
    print(f"YEAR: {year}")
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

    # Common shops, ignoring month
    common_shops = pd.merge(
        transactions[KEYS].drop_duplicates(),
        cards[KEYS].drop_duplicates(),
        on=KEYS,
        how="inner"
    )

    # Exact matching shop-month-year records
    exact_matches = pd.merge(
        transactions[FULL_KEYS],
        cards[FULL_KEYS],
        on=FULL_KEYS,
        how="inner"
    )

    print("Transaction records:", len(transactions))
    print("Card Status records:", len(cards))
    print("Common shops:", len(common_shops))
    print("Exact matching records:", len(exact_matches))

    print(
        "Transaction month:",
        sorted(transactions["month"].unique())
    )

    print(
        "Card Status month:",
        sorted(cards["month"].unique())
    )

print("\nMATCHING CHECK COMPLETED!")
