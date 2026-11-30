
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CLUSTER_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_transaction_kmeans_final.csv"
)

FEATURE_FILE = (
    BASE_DIR / "outputs" / "features" /
    "pds_feature_engineered_corrected.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("FINAL CLUSTER PERSONA PROFILING")
print("======================================")

clusters = pd.read_csv(CLUSTER_FILE)
features = pd.read_csv(FEATURE_FILE)

keys = ["distCode", "shopNo", "year", "transactionMonth"]

# Keep only cluster labels and matching keys
cluster_labels = clusters[keys + ["cluster"]].copy()

# Merge cluster labels with original feature values
df = features.merge(
    cluster_labels,
    on=keys,
    how="inner"
)

print("\nMerged Records:", len(df))

# Calculate actual transaction profiles
profile = df.groupby("cluster").agg(
    total_records=("shopNo", "count"),
    avg_transactions=("noOfTrans", "mean"),
    median_transactions=("noOfTrans", "median"),
    avg_total_rice=("totalRice", "mean"),
    avg_wheat=("wheat", "mean"),
    avg_other_shop_transactions=("otherShopTransCnt", "mean"),
    avg_transaction_volatility=("transaction_volatility", "mean")
).round(2)

print("\nFINAL CLUSTER PROFILES")
print(profile.to_string())

profile.to_csv(
    OUTPUT_DIR / "final_cluster_persona_profile.csv"
)

# District distribution
district_profile = (
    df.groupby(["cluster", "distName"])
    .size()
    .reset_index(name="shop_records")
)

district_profile = district_profile.sort_values(
    ["cluster", "shop_records"],
    ascending=[True, False]
)

print("\nTOP 5 DISTRICTS IN EACH CLUSTER")

for cluster_id in sorted(df["cluster"].unique()):
    print(f"\nCluster {cluster_id}:")
    print(
        district_profile[
            district_profile["cluster"] == cluster_id
        ].head(5).to_string(index=False)
    )

district_profile.to_csv(
    OUTPUT_DIR / "final_cluster_district_distribution.csv",
    index=False
)

print("\nSaved: final_cluster_persona_profile.csv")
print("Saved: final_cluster_district_distribution.csv")

print("\nFinal Cluster Persona Profiling Completed!")
