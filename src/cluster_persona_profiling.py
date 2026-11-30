
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CLUSTER_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_transaction_kmeans_clustered.csv"
)

RAW_FILE = (
    BASE_DIR / "outputs" / "integrated" /
    "telangana_pds_integrated_2023_2025.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("K-MEANS CLUSTER PERSONA PROFILING")
print("======================================")

clustered = pd.read_csv(CLUSTER_FILE)
raw = pd.read_csv(RAW_FILE)

keys = [
    "distCode",
    "shopNo",
    "year",
    "transactionMonth"
]

# Merge cluster labels with original records
df = clustered[keys + ["kmeans_cluster"]].merge(
    raw,
    on=keys,
    how="left"
)

# Calculate original rice quantity
df["totalRice"] = (
    df["riceAfsc"].fillna(0)
    + df["riceFsc"].fillna(0)
    + df["riceAap"].fillna(0)
)

# Calculate volatility from original transaction data
volatility = (
    raw.groupby(["distCode", "shopNo"])["noOfTrans"]
    .agg(["mean", "std"])
    .reset_index()
)

volatility["transaction_volatility"] = (
    volatility["std"] / volatility["mean"].replace(0, pd.NA)
)

df = df.merge(
    volatility[["distCode", "shopNo", "transaction_volatility"]],
    on=["distCode", "shopNo"],
    how="left"
)

# Original-value cluster profile
features = [
    "noOfTrans",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

profile = (
    df.groupby("kmeans_cluster")[features]
    .mean()
    .round(2)
)

profile["shop_records"] = (
    df.groupby("kmeans_cluster").size()
)

print("\nOriginal Value Cluster Profiles:")
print(profile.to_string())

# District distribution by cluster
district_profile = pd.crosstab(
    df["kmeans_cluster"],
    df["distName"]
)

print("\nCluster-wise Top Districts:")

for cluster in district_profile.index:
    top = district_profile.loc[cluster].nlargest(5)

    print(f"\nCluster {cluster}:")
    print(top.to_string())

# Save reports
profile.to_csv(
    OUTPUT_DIR / "cluster_persona_profile_original.csv"
)

district_profile.to_csv(
    OUTPUT_DIR / "cluster_district_distribution.csv"
)

print("\nSaved:")
print("cluster_persona_profile_original.csv")
print("cluster_district_distribution.csv")

print("\nCluster Persona Profiling Completed!")
