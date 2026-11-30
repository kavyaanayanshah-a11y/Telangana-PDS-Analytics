
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "outputs" / "integrated" /
    "telangana_pds_integrated_2023_2025.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("TELANGANA PDS - FEATURE ENGINEERING")
print("======================================")

# Load integrated dataset
df = pd.read_csv(DATA_FILE)

# ------------------------------------
# 1. Total Rice
# ------------------------------------

rice_columns = ["riceAfsc", "riceFsc", "riceAap"]

df["totalRice"] = df[rice_columns].fillna(0).sum(axis=1)

# ------------------------------------
# 2. Utilization Ratio
# ------------------------------------

df["utilization_ratio"] = np.where(
    df["totalRcs"] > 0,
    df["noOfTrans"] / df["totalRcs"],
    np.nan
)

# ------------------------------------
# 3. Rice-to-Wheat Ratio
# ------------------------------------

df["rice_to_wheat_ratio"] = np.where(
    df["wheat"] > 0,
    df["totalRice"] / df["wheat"],
    np.nan
)

# ------------------------------------
# 4. Transaction Standard Deviation
# ------------------------------------

shop_keys = ["distCode", "shopNo"]

df["transaction_std"] = (
    df.groupby(shop_keys)["noOfTrans"]
    .transform("std")
)

# ------------------------------------
# 5. Transaction Volatility
# ------------------------------------

shop_mean = (
    df.groupby(shop_keys)["noOfTrans"]
    .transform("mean")
)

df["transaction_volatility"] = np.where(
    shop_mean > 0,
    df["transaction_std"] / shop_mean,
    np.nan
)

# ------------------------------------
# Save Engineered Dataset
# ------------------------------------

output_file = OUTPUT_DIR / "pds_feature_engineered.csv"

df.to_csv(output_file, index=False)

# ------------------------------------
# Display Results
# ------------------------------------

new_features = [
    "totalRice",
    "utilization_ratio",
    "rice_to_wheat_ratio",
    "transaction_std",
    "transaction_volatility"
]

print("\nNew Features Created:")
print(new_features)

print("\nFeature Sample:")
print(df[new_features].head(10))

print("\nMissing Values in New Features:")
print(df[new_features].isnull().sum())

print("\nFinal Dataset Shape:", df.shape)

print("\nFeature Engineering Completed!")
print("Saved File:", output_file)
