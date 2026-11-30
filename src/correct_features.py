
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "integrated" /
    "telangana_pds_integrated_2023_2025.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("CORRECTED FEATURE ENGINEERING")
print("======================================")

df = pd.read_csv(INPUT_FILE)

# Total Rice
df["totalRice"] = (
    df[["riceAfsc", "riceFsc", "riceAap"]]
    .fillna(0)
    .sum(axis=1)
)

# Check whether transaction and card snapshots
# belong to the same month
df["same_month"] = (
    df["transactionMonth"] == df["cardStatusMonth"]
)

# Calculate utilization only for same-month records
df["utilization_ratio"] = np.where(
    df["same_month"] & (df["totalRcs"] > 0),
    df["noOfTrans"] / df["totalRcs"],
    np.nan
)

# Rice-to-Wheat ratio
df["rice_to_wheat_ratio"] = np.where(
    df["wheat"] > 0,
    df["totalRice"] / df["wheat"],
    np.nan
)

# Transaction standard deviation by shop
shop_keys = ["distCode", "shopNo"]

df["transaction_std"] = (
    df.groupby(shop_keys)["noOfTrans"]
    .transform("std")
)

# Transaction volatility
shop_mean = (
    df.groupby(shop_keys)["noOfTrans"]
    .transform("mean")
)

df["transaction_volatility"] = np.where(
    shop_mean > 0,
    df["transaction_std"] / shop_mean,
    np.nan
)

# Save corrected dataset
output_file = (
    OUTPUT_DIR / "pds_feature_engineered_corrected.csv"
)

df.to_csv(output_file, index=False)

print("\nSame-month records:")
print(df["same_month"].value_counts())

print("\nCorrected Utilization Statistics:")
print(df["utilization_ratio"].describe())

print("\nMissing Values:")
print(df[
    [
        "utilization_ratio",
        "rice_to_wheat_ratio",
        "transaction_std",
        "transaction_volatility"
    ]
].isnull().sum())

print("\nFinal Dataset Shape:", df.shape)

print("\nCorrected Feature Engineering Completed!")
print("Saved:", output_file)
