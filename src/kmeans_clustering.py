
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_clustering_ready.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n======================================")
print("TELANGANA PDS - PCA AND K-MEANS")
print("======================================")

# Load clustering-ready dataset
df = pd.read_csv(INPUT_FILE)

metadata_columns = [
    "distCode", "distName", "shopNo", "year"
]

features = [
    "utilization_ratio",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

X = df[features]

print("\nDataset Shape:", df.shape)

# ------------------------------------
# 1. Elbow Method
# ------------------------------------

print("\nRunning Elbow Method...")

inertias = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X)
    inertias.append(model.inertia_)

    print(f"K = {k}, Inertia = {model.inertia_:.2f}")

plt.figure(figsize=(8, 5))
plt.plot(range(2, 9), inertias, marker="o")

plt.title("K-Means Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(range(2, 9))
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "elbow_method.png")
plt.close()

# ------------------------------------
# 2. Silhouette Score for K = 4 and 5
# ------------------------------------

print("\nCalculating Silhouette Scores...")

scores = {}

for k in [4, 5]:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    score = silhouette_score(
        X,
        labels,
        sample_size=min(5000, len(X)),
        random_state=42
    )

    scores[k] = score

    print(f"K = {k}, Silhouette Score = {score:.4f}")

# Select the better score
best_k = max(scores, key=scores.get)

print("\nSelected Number of Clusters:", best_k)

# ------------------------------------
# 3. Final K-Means Model
# ------------------------------------

print("\nTraining Final K-Means Model...")

final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["cluster"] = final_model.fit_predict(X)

# Save trained model
import joblib

joblib.dump(
    final_model,
    OUTPUT_DIR / "kmeans_model.pkl"
)

# ------------------------------------
# 4. Cluster Distribution
# ------------------------------------

print("\nCluster Distribution:")
print(df["cluster"].value_counts().sort_index())

# ------------------------------------
# 5. Cluster Profile
# ------------------------------------

cluster_profile = (
    df.groupby("cluster")[features]
    .mean()
)

print("\nCluster Profile:")
print(cluster_profile.round(3))

cluster_profile.to_csv(
    OUTPUT_DIR / "cluster_profile.csv"
)

# ------------------------------------
# 6. PCA - 2D Visualization
# ------------------------------------

print("\nApplying PCA...")

pca = PCA(n_components=2)

pca_values = pca.fit_transform(X)

df["PCA1"] = pca_values[:, 0]
df["PCA2"] = pca_values[:, 1]

explained_variance = pca.explained_variance_ratio_

print(
    "\nPCA Explained Variance:",
    explained_variance.round(4)
)

print(
    "Total Explained Variance:",
    round(explained_variance.sum() * 100, 2),
    "%"
)

# Plot PCA visualization
plt.figure(figsize=(10, 7))

plt.scatter(
    df["PCA1"],
    df["PCA2"],
    c=df["cluster"],
    cmap="viridis",
    alpha=0.5,
    s=8
)

plt.title("Telangana PDS - K-Means Clusters using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "pca_clusters.png")
plt.close()

# ------------------------------------
# 7. Save Clustered Dataset
# ------------------------------------

output_file = OUTPUT_DIR / "pds_kmeans_clustered.csv"

df.to_csv(output_file, index=False)

# ------------------------------------
# Final Results
# ------------------------------------

print("\n======================================")
print("K-MEANS CLUSTERING COMPLETED!")
print("======================================")

print("\nSelected K:", best_k)
print("\nSilhouette Scores:", scores)
print("\nOutput File:", output_file)
print("\nPCA Plot:", OUTPUT_DIR / "pca_clusters.png")
print("\nElbow Plot:", OUTPUT_DIR / "elbow_method.png")
