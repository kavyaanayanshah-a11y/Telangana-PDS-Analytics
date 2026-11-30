
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

KMEANS_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_transaction_kmeans_final.csv"
)

DBSCAN_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_dbscan_clustered.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

KEYS = ["distCode", "shopNo", "year", "transactionMonth"]

print("\n======================================")
print("K-MEANS VS DBSCAN COMPARISON")
print("======================================")

kmeans = pd.read_csv(KMEANS_FILE)
dbscan = pd.read_csv(DBSCAN_FILE)

# Keep identifiers and cluster labels
kmeans_data = kmeans[KEYS + ["cluster"]].copy()

dbscan_data = dbscan[KEYS + ["dbscan_cluster"]].copy()

# Merge both clustering results
comparison = kmeans_data.merge(
    dbscan_data,
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

print("\nK-Means Records:", len(kmeans))
print("DBSCAN Records:", len(dbscan))
print("Matched Records:", len(comparison))

# K-Means distribution
print("\nK-MEANS DISTRIBUTION")
print(comparison["cluster"].value_counts().sort_index())

# DBSCAN distribution
print("\nDBSCAN DISTRIBUTION")
print(comparison["dbscan_cluster"].value_counts().sort_index())

# Cross comparison
cross_table = pd.crosstab(
    comparison["cluster"],
    comparison["dbscan_cluster"],
    margins=True
)

print("\nK-MEANS vs DBSCAN CROSS-TABULATION")
print(cross_table)

cross_table.to_csv(
    OUTPUT_DIR / "kmeans_dbscan_cross_comparison.csv"
)

# Count DBSCAN noise records inside each K-Means cluster
noise_summary = (
    comparison.assign(
        is_noise=comparison["dbscan_cluster"] == -1
    )
    .groupby("cluster")
    .agg(
        total_records=("shopNo", "count"),
        dbscan_noise_records=("is_noise", "sum")
    )
)

noise_summary["noise_percentage"] = (
    noise_summary["dbscan_noise_records"]
    / noise_summary["total_records"] * 100
).round(2)

print("\nDBSCAN NOISE BY K-MEANS CLUSTER")
print(noise_summary)

noise_summary.to_csv(
    OUTPUT_DIR / "dbscan_noise_by_kmeans_cluster.csv"
)

print("\nSaved: kmeans_dbscan_cross_comparison.csv")
print("Saved: dbscan_noise_by_kmeans_cluster.csv")

print("\nClustering Comparison Completed!")
