
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ANOMALY_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "dbscan_anomalies.csv"
)

RAW_FILE = (
    BASE_DIR / "outputs" / "integrated" /
    "telangana_pds_integrated_2023_2025.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("RAW DATA ANOMALY ANALYSIS")
print("======================================")

anomalies = pd.read_csv(ANOMALY_FILE)
raw = pd.read_csv(RAW_FILE)

keys = [
    "distCode",
    "shopNo",
    "year",
    "transactionMonth"
]

print("\nAnomaly Records:", len(anomalies))
print("Integrated Records:", len(raw))

# Merge with original transaction data
raw_anomalies = anomalies[keys].merge(
    raw,
    on=keys,
    how="left",
    indicator=True
)

print("\nMerge Status:")
print(raw_anomalies["_merge"].value_counts())

columns = [
    "distName",
    "shopNo",
    "year",
    "transactionMonth",
    "noOfTrans",
    "totalRcs",
    "riceAfsc",
    "riceFsc",
    "riceAap",
    "wheat",
    "otherShopTransCnt"
]

available_columns = [
    col for col in columns
    if col in raw_anomalies.columns
]

result = raw_anomalies[available_columns].copy()

print("\nFirst 15 Raw Anomaly Records:")
print(result.head(15).to_string(index=False))

numeric_columns = [
    col for col in [
        "noOfTrans",
        "totalRcs",
        "wheat",
        "otherShopTransCnt"
    ]
    if col in result.columns
]

print("\nActual Transaction Statistics:")
print(result[numeric_columns].describe().round(2))

output_file = (
    OUTPUT_DIR / "dbscan_anomalies_raw_values.csv"
)

result.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nRaw Data Anomaly Analysis Completed!")
