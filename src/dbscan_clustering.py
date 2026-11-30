
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "transaction_clustering_ready.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("TELANGANA PDS - DBSCAN CLUSTERING")
print("======================================")

df = pd.read_csv(INPUT_FILE)

features = [
    "noOfTrans",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

X = df[features]

# ------------------------------------
# 1. DBSCAN Model
# ------------------------------------

print("\nTraining DBSCAN Model...")

dbscan = DBSCAN(
    eps=0.8,
    min_samples=10,
    n_jobs=1
)

labels = dbscan.fit_predict(X)

df["dbscan_cluster"] = labels

# Save model
joblib.dump(
    dbscan,
    OUTPUT_DIR / "dbscan_model.pkl"
)

# ------------------------------------
# 2. Cluster Distribution
# ------------------------------------

print("\nDBSCAN Cluster Distribution:")
print(df["dbscan_cluster"].value_counts().sort_index())

unique_labels = set(labels)

number_of_clusters = len(
    unique_labels - {-1}
)

noise_count = int(np.sum(labels == -1))

noise_percentage = (
    noise_count / len(df)
) * 100

print("\nNumber of Clusters:", number_of_clusters)
print("Noise / Outlier Records:", noise_count)
print("Noise Percentage:", round(noise_percentage, 2), "%")

# ------------------------------------
# 3. Silhouette Score
# ------------------------------------

non_noise_mask = labels != -1
non_noise_labels = labels[non_noise_mask]

if (
    len(set(non_noise_labels)) >= 2
    and len(non_noise_labels) > 1
):
    score = silhouette_score(
        X.loc[non_noise_mask],
        non_noise_labels,
        sample_size=min(5000, len(non_noise_labels)),
        random_state=42
    )

    print("\nDBSCAN Silhouette Score:", round(score, 4))

else:
    print("\nSilhouette Score unavailable:")
    print("DBSCAN did not create at least two non-noise clusters.")

# ------------------------------------
# 4. PCA Visualization
# ------------------------------------

print("\nApplying PCA...")

pca = PCA(n_components=2)

pca_values = pca.fit_transform(X)

df["PCA1"] = pca_values[:, 0]
df["PCA2"] = pca_values[:, 1]

print(
    "PCA Explained Variance:",
    round(pca.explained_variance_ratio_.sum() * 100, 2),
    "%"
)

plt.figure(figsize=(10, 7))

plt.scatter(
    df["PCA1"],
    df["PCA2"],
    c=df["dbscan_cluster"],
    cmap="viridis",
    s=8,
    alpha=0.5
)

plt.title("DBSCAN - Telangana PDS Shop Clusters")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.colorbar(label="DBSCAN Cluster")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "dbscan_clusters.png"
)

plt.close()

# ------------------------------------
# 5. Save Anomaly Records
# ------------------------------------

anomalies = df[df["dbscan_cluster"] == -1].copy()

anomaly_file = (
    OUTPUT_DIR / "dbscan_anomalies.csv"
)

anomalies.to_csv(anomaly_file, index=False)

# Save complete clustered dataset
output_file = (
    OUTPUT_DIR / "pds_dbscan_clustered.csv"
)

df.to_csv(output_file, index=False)

# ------------------------------------
# 6. Final Summary
# ------------------------------------

print("\n======================================")
print("DBSCAN COMPLETED!")
print("======================================")

print("\nAnomaly File:", anomaly_file)
print("Clustered Dataset:", output_file)
print("PCA Graph:", OUTPUT_DIR / "dbscan_clusters.png")
