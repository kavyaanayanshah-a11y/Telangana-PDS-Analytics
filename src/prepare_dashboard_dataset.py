
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TRANSACTION_FILE = (
    BASE_DIR / "outputs" / "integrated" /
    "telangana_pds_integrated_2023_2025.csv"
)

KMEANS_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_transaction_kmeans_final.csv"
)

DBSCAN_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_dbscan_clustered.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "dashboard"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "telangana_pds_dashboard_data.csv"

KEYS = ["distCode", "shopNo", "year", "transactionMonth"]

print("\n======================================")
print("DASHBOARD MASTER DATASET PREPARATION")
print("======================================")

# Load datasets
transactions = pd.read_csv(TRANSACTION_FILE)
kmeans = pd.read_csv(KMEANS_FILE)
dbscan = pd.read_csv(DBSCAN_FILE)

print("\nLoaded Records:")
print("Transactions:", len(transactions))
print("K-Means:", len(kmeans))
print("DBSCAN:", len(dbscan))

# Select cluster labels
kmeans_data = kmeans[KEYS + ["cluster"]].copy()
dbscan_data = dbscan[KEYS + ["dbscan_cluster"]].copy()

# Merge K-Means labels
df = transactions.merge(
    kmeans_data,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

# Merge DBSCAN labels
df = df.merge(
    dbscan_data,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

# Assign readable cluster personas
persona_map = {
    0: "Moderate Activity Shops",
    1: "High Distribution Shops",
    2: "Low Activity Shops",
    3: "High Volatility Shops"
}

df["cluster_persona"] = df["cluster"].map(persona_map)

# Identify DBSCAN noise records
df["is_anomaly"] = df["dbscan_cluster"].eq(-1)

# Validate required GPS columns
required_gps = ["latitude", "longitude"]

for col in required_gps:
    if col not in df.columns:
        raise ValueError(f"Missing required GPS column: {col}")

# Convert GPS values to numeric
df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

# Validate coordinate ranges
valid_coordinates = (
    df["latitude"].between(-90, 90) &
    df["longitude"].between(-180, 180)
)

df.loc[~valid_coordinates, ["latitude", "longitude"]] = pd.NA

print("\nFinal Dataset Shape:", df.shape)

print("\nMissing Labels:")
print("K-Means:", df["cluster"].isna().sum())
print("DBSCAN:", df["dbscan_cluster"].isna().sum())

print("\nMissing GPS:")
print("Latitude:", df["latitude"].isna().sum())
print("Longitude:", df["longitude"].isna().sum())

print("\nCluster Persona Distribution:")
print(df["cluster_persona"].value_counts(dropna=False))

print("\nAnomaly Distribution:")
print(df["is_anomaly"].value_counts(dropna=False))

# Save final dashboard dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)
print("\nDashboard Dataset Preparation Completed!")
