
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "features" /
    "pds_feature_engineered_corrected.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("TRANSACTION-BASED CLUSTERING PREPARATION")
print("======================================")

df = pd.read_csv(INPUT_FILE)

metadata = [
    "distCode",
    "distName",
    "shopNo",
    "year",
    "transactionMonth",
    "cardStatusMonth",
    "same_month",
    "utilization_ratio"
]

features = [
    "noOfTrans",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

cluster_df = df[metadata + features].copy()

cluster_df[features] = cluster_df[features].replace(
    [np.inf, -np.inf], np.nan
)

print("\nMissing Values Before Imputation:")
print(cluster_df[features].isnull().sum())

# Median imputation
for column in features:
    median_value = cluster_df[column].median()
    cluster_df[column] = cluster_df[column].fillna(
        median_value
    )

# Log transformation
log_features = [
    "noOfTrans",
    "totalRice",
    "wheat",
    "otherShopTransCnt"
]

for column in log_features:
    cluster_df[column] = np.log1p(
        cluster_df[column].clip(lower=0)
    )

# Standard scaling
scaler = StandardScaler()

scaled_values = scaler.fit_transform(
    cluster_df[features]
)

scaled_df = pd.DataFrame(
    scaled_values,
    columns=features
)

final_df = pd.concat(
    [
        cluster_df[metadata].reset_index(drop=True),
        scaled_df.reset_index(drop=True)
    ],
    axis=1
)

output_file = (
    OUTPUT_DIR / "transaction_clustering_ready.csv"
)

final_df.to_csv(output_file, index=False)

joblib.dump(
    scaler,
    OUTPUT_DIR / "transaction_scaler.pkl"
)

print("\nMissing Values After Preparation:")
print(final_df[features].isnull().sum())

print("\nFinal Dataset Shape:", final_df.shape)

print("\nFeatures Used:")
print(features)

print("\nSaved:", output_file)

print("\nTransaction-Based Clustering Preparation Completed!")
