
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "outputs" / "integrated" /
    "telangana_pds_integrated_2023_2025.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load integrated dataset
df = pd.read_csv(DATA_FILE)

print("\n======================================")
print("TELANGANA PDS - EXPLORATORY DATA ANALYSIS")
print("======================================")

print("\nDataset Shape:", df.shape)

print("\nYear-wise Records:")
print(df.groupby("year").size())

# ------------------------------------
# 1. Other Shop Transactions Trend
# ------------------------------------

other_shop_trend = (
    df.groupby("year")["otherShopTransCnt"]
    .sum()
)

print("\nOther Shop Transactions by Year:")
print(other_shop_trend)

plt.figure(figsize=(9, 5))
other_shop_trend.plot(kind="bar")

plt.title("Other Shop Transactions by Year")
plt.xlabel("Year")
plt.ylabel("Total Other Shop Transactions")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "other_shop_trend.png")
plt.close()

# ------------------------------------
# 2. Correlation: totalRcs vs noOfTrans
# ------------------------------------

# Compare only records where both datasets
# refer to the same month.
same_month = df[
    df["transactionMonth"] == df["cardStatusMonth"]
].copy()

same_month = same_month.dropna(
    subset=["totalRcs", "noOfTrans"]
)

print("\nSame-month records for correlation:")
print(len(same_month))

if len(same_month) > 1:

    correlation = same_month[
        ["totalRcs", "noOfTrans"]
    ].corr()

    print("\nCorrelation Matrix:")
    print(correlation)

    plt.figure(figsize=(7, 5))

    plt.scatter(
        same_month["totalRcs"],
        same_month["noOfTrans"],
        alpha=0.4
    )

    plt.title("Total Ration Cards vs Transactions")
    plt.xlabel("Total Ration Cards")
    plt.ylabel("Number of Transactions")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "rcs_transactions_correlation.png")
    plt.close()

# ------------------------------------
# 3. District-wise Rice and Wheat
# ------------------------------------

df["totalRice"] = (
    df["riceAfsc"].fillna(0) +
    df["riceFsc"].fillna(0) +
    df["riceAap"].fillna(0)
)

district_food = (
    df.groupby("distName")[
        ["totalRice", "wheat"]
    ]
    .sum()
    .sort_values("totalRice", ascending=False)
)

print("\nDistrict-wise Rice and Wheat:")
print(district_food)

district_food.to_csv(
    OUTPUT_DIR / "district_rice_wheat.csv"
)

district_food.plot(
    kind="bar",
    figsize=(15, 6)
)

plt.title("District-wise Rice and Wheat Distribution")
plt.xlabel("District")
plt.ylabel("Total Quantity")
plt.xticks(rotation=90)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "district_rice_wheat.png")
plt.close()

# ------------------------------------
# 4. Seasonality Data Availability
# ------------------------------------

month_summary = (
    df.groupby(["year", "transactionMonth"])
    .size()
    .reset_index(name="records")
)

print("\nAvailable Transaction Months:")
print(month_summary)

month_summary.to_csv(
    OUTPUT_DIR / "available_months.csv",
    index=False
)

print("\n======================================")
print("EDA ANALYSIS COMPLETED!")
print("Output Folder:", OUTPUT_DIR)
print("======================================")
