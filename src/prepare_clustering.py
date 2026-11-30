
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "features" /
    "pds_feature_engineered.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("TELANGANA PDS - CLUSTERING PREPARATION")
print("======================================")

# Load feature-engineered dataset
df = pd.read_csv(INPUT_FILE)

# Features selected for clustering
features = [
    "utilization_ratio",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

# Keep shop identification and year separately
metadata_columns = [
    "distCode",
    "distName",
    "shopNo",
    "year"
]

# Create clustering dataset
cluster_df = df[metadata_columns + features].copy()

# Replace infinite values with missing values
cluster_df[features] = cluster_df[features].replace(
    [np.inf, -np.inf], np.nan
)

print("\nMissing Values Before Imputation:")
print(cluster_df[features].isnull().sum())

# Median imputation for missing feature values
for column in features:
    median_value = cluster_df[column].median()

    cluster_df[column] = cluster_df[column].fillna(
        median_value
    )

# Apply log transformation to skewed quantity features
log_features = [
    "totalRice",
    "wheat",
    "otherShopTransCnt"
]

for column in log_features:
    cluster_df[column] = np.log1p(
        cluster_df[column].clip(lower=0)
    )

# Standardize selected features
scaler = StandardScaler()

scaled_values = scaler.fit_transform(
    cluster_df[features]
)

scaled_df = pd.DataFrame(
    scaled_values,
    columns=features
)

# Save metadata with scaled features
final_df = pd.concat(
    [
        cluster_df[metadata_columns].reset_index(drop=True),
        scaled_df.reset_index(drop=True)
    ],
    axis=1
)

# Save prepared dataset
output_file = OUTPUT_DIR / "pds_clustering_ready.csv"

final_df.to_csv(output_file, index=False)

# Save scaler for later dashboard use
import joblib

joblib.dump(
    scaler,
    OUTPUT_DIR / "scaler.pkl"
)

print("\nMissing Values After Imputation:")
print(final_df[features].isnull().sum())

print("\nClustering Features:")
print(features)

print("\nFinal Dataset Shape:", final_df.shape)

print("\nSample Scaled Data:")
print(final_df.head())

print("\nClustering Preparation Completed!")
print("Saved:", output_file)
