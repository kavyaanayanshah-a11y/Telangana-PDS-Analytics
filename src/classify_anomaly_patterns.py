
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = (
    BASE_DIR / "outputs" / "integrated" /
    "telangana_pds_integrated_2023_2025.csv"
)

ANOMALY_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "dbscan_anomalies_raw_values.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("ANOMALY PATTERN CLASSIFICATION")
print("======================================")

raw = pd.read_csv(RAW_FILE)
anomalies = pd.read_csv(ANOMALY_FILE)

# Calculate year-wise transaction thresholds
thresholds = (
    raw.groupby("year")["noOfTrans"]
    .quantile([0.05, 0.95])
    .unstack()
    .reset_index()
)

thresholds.columns = [
    "year",
    "low_threshold",
    "high_threshold"
]

print("\nYear-wise Transaction Thresholds:")
print(thresholds.to_string(index=False))

# Merge thresholds into anomaly records
result = anomalies.merge(
    thresholds,
    on="year",
    how="left"
)

# Classify transaction patterns
result["transaction_pattern"] = np.select(
    [
        result["noOfTrans"] <= result["low_threshold"],
        result["noOfTrans"] >= result["high_threshold"]
    ],
    [
        "Low Transactions",
        "High Transactions"
    ],
    default="Typical Transactions"
)

# Check missing RCS
result["data_quality_issue"] = np.where(
    result["totalRcs"].isna(),
    "Missing totalRcs",
    "No Missing totalRcs"
)

print("\n1. Transaction Pattern Summary:")

pattern_summary = (
    result["transaction_pattern"]
    .value_counts()
    .reset_index()
)

pattern_summary.columns = [
    "transaction_pattern",
    "record_count"
]

pattern_summary["percentage"] = (
    pattern_summary["record_count"]
    / len(result) * 100
).round(2)

print(pattern_summary.to_string(index=False))

print("\n2. Year-wise Pattern Summary:")

year_summary = pd.crosstab(
    result["year"],
    result["transaction_pattern"]
)

print(year_summary)

print("\n3. Data Quality Summary:")

print(result["data_quality_issue"].value_counts())

# Save reports
pattern_summary.to_csv(
    OUTPUT_DIR / "anomaly_pattern_summary.csv",
    index=False
)

year_summary.to_csv(
    OUTPUT_DIR / "anomaly_year_pattern_summary.csv"
)

result.to_csv(
    OUTPUT_DIR / "dbscan_anomalies_classified.csv",
    index=False
)

print("\nSaved Reports:")
print("anomaly_pattern_summary.csv")
print("anomaly_year_pattern_summary.csv")
print("dbscan_anomalies_classified.csv")

print("\nAnomaly Pattern Classification Completed!")
