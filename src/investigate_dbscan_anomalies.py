
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "dbscan_anomalies.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("DBSCAN ANOMALY INVESTIGATION")
print("======================================")

df = pd.read_csv(INPUT_FILE)

print("\nTotal Anomalies:", len(df))

# District-wise anomalies
print("\n1. District-wise Anomalies:")

district_summary = (
    df.groupby(["distCode", "distName"])
    .size()
    .reset_index(name="anomaly_count")
    .sort_values("anomaly_count", ascending=False)
)

print(district_summary.to_string(index=False))

# Year-wise anomalies
print("\n2. Year-wise Anomalies:")

print(df["year"].value_counts().sort_index())

# Shop-wise anomalies
print("\n3. Top 15 Shops with Anomalies:")

shop_summary = (
    df.groupby(["distName", "shopNo"])
    .size()
    .reset_index(name="anomaly_count")
    .sort_values("anomaly_count", ascending=False)
)

print(shop_summary.head(15).to_string(index=False))

# Transaction statistics
print("\n4. Anomaly Transaction Statistics:")

columns = [
    "noOfTrans",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

print(df[columns].describe().round(2))

# Save reports
district_summary.to_csv(
    OUTPUT_DIR / "dbscan_anomalies_by_district.csv",
    index=False
)

shop_summary.to_csv(
    OUTPUT_DIR / "dbscan_anomalies_by_shop.csv",
    index=False
)

print("\nInvestigation reports saved successfully!")
