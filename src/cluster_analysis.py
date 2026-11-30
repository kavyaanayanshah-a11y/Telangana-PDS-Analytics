
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CLUSTER_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_kmeans_clustered.csv"
)

FEATURE_FILE = (
    BASE_DIR / "outputs" / "features" /
    "pds_feature_engineered.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("TELANGANA PDS - CLUSTER ANALYSIS")
print("======================================")

cluster_df = pd.read_csv(CLUSTER_FILE)
feature_df = pd.read_csv(FEATURE_FILE)

# Attach cluster labels to original feature values.
# Both files were created from the same row order.
df = feature_df.copy()
df["cluster"] = cluster_df["cluster"].values

# Original, unscaled feature columns
profile_columns = [
    "utilization_ratio",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

# ------------------------------------
# 1. Original Cluster Profiles
# ------------------------------------

profile = df.groupby("cluster")[profile_columns].mean()

print("\nOriginal Cluster Profiles:")
print(profile.round(3))

profile.to_csv(
    OUTPUT_DIR / "cluster_profile_original.csv"
)

# ------------------------------------
# 2. Cluster Sizes
# ------------------------------------

print("\nCluster Sizes:")
print(df["cluster"].value_counts().sort_index())

# ------------------------------------
# 3. Utilization Ratio Investigation
# ------------------------------------

print("\nUtilization Ratio Statistics:")
print(df["utilization_ratio"].describe())

# ------------------------------------
# 4. Investigate Cluster 3
# ------------------------------------

cluster_3 = df[df["cluster"] == 3].copy()

print("\nCluster 3 Records:")
print(
    cluster_3[
        [
            "distName",
            "shopNo",
            "year",
            "transactionMonth",
            "cardStatusMonth",
            "noOfTrans",
            "totalRcs",
            "utilization_ratio"
        ]
    ].to_string(index=False)
)

cluster_3.to_csv(
    OUTPUT_DIR / "cluster_3_investigation.csv",
    index=False
)

# ------------------------------------
# 5. Month Match Summary by Cluster
# ------------------------------------

df["same_month"] = (
    df["transactionMonth"] == df["cardStatusMonth"]
)

print("\nSame-month vs Different-month Records:")
print(
    df.groupby("cluster")["same_month"]
    .value_counts()
    .unstack(fill_value=0)
)

print("\n======================================")
print("CLUSTER ANALYSIS COMPLETED!")
print("======================================")
