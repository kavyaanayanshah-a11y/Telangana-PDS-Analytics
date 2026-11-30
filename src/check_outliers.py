
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = (
    BASE_DIR / "outputs" / "features" /
    "pds_feature_engineered.csv"
)

df = pd.read_csv(FILE)

print("\n======================================")
print("UTILIZATION RATIO OUTLIER INVESTIGATION")
print("======================================")

# Overall utilization statistics
print("\nUtilization Ratio Statistics:")
print(df["utilization_ratio"].describe(
    percentiles=[0.90, 0.95, 0.99, 0.995]
))

# Check extreme utilization records
outliers = df[
    df["utilization_ratio"] > 2
].copy()

print("\nRecords with utilization_ratio > 2:")
print("Total:", len(outliers))

columns = [
    "distName",
    "shopNo",
    "year",
    "transactionMonth",
    "cardStatusMonth",
    "noOfTrans",
    "totalRcs",
    "utilization_ratio"
]

print("\nExtreme Records:")
print(outliers[columns].head(30).to_string(index=False))

# Check month mismatch
outliers["month_match"] = (
    outliers["transactionMonth"] ==
    outliers["cardStatusMonth"]
)

print("\nOutlier Month Match:")
print(outliers["month_match"].value_counts())

# Save investigation output
output_file = (
    BASE_DIR / "outputs" / "clustering" /
    "utilization_outliers.csv"
)

outliers[columns].to_csv(output_file, index=False)

print("\nOutlier investigation completed!")
print("Saved:", output_file)
