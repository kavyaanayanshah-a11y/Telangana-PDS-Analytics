
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_clustering_ready_corrected.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("CORRECTED K-MEANS CLUSTERING")
print("======================================")

df = pd.read_csv(INPUT_FILE)

features = [
    "utilization_ratio",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

# Include snapshot matching indicator
X = df[features].copy()
X["same_month"] = df["same_month"].astype(int)

# ------------------------------------
# 1. Compare K values
# ------------------------------------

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

best_k = max(scores, key=scores.get)

print("\nSelected K:", best_k)

# ------------------------------------
# 2. Final Model
# ------------------------------------

final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["cluster"] = final_model.fit_predict(X)

joblib.dump(
    final_model,
    OUTPUT_DIR / "corrected_kmeans_model.pkl"
)

# ------------------------------------
# 3. Cluster Distribution
# ------------------------------------

print("\nCluster Distribution:")
print(df["cluster"].value_counts().sort_index())

# ------------------------------------
# 4. Cluster Profiles
# ------------------------------------

profile = df.groupby("cluster")[features].mean()

print("\nCluster Profile:")
print(profile.round(3))

profile.to_csv(
    OUTPUT_DIR / "corrected_cluster_profile.csv"
)

# Snapshot match percentage by cluster
match_profile = df.groupby("cluster")["same_month"].mean()

print("\nSame-month Percentage by Cluster:")
print((match_profile * 100).round(2))

# ------------------------------------
# 5. PCA Visualization
# ------------------------------------

pca = PCA(n_components=2)

pca_values = pca.fit_transform(X)

df["PCA1"] = pca_values[:, 0]
df["PCA2"] = pca_values[:, 1]

print("\nPCA Explained Variance:")
print(pca.explained_variance_ratio_.round(4))

print(
    "Total Explained Variance:",
    round(pca.explained_variance_ratio_.sum() * 100, 2),
    "%"
)

plt.figure(figsize=(10, 7))

plt.scatter(
    df["PCA1"],
    df["PCA2"],
    c=df["cluster"],
    cmap="viridis",
    alpha=0.5,
    s=8
)

plt.title("Corrected Telangana PDS K-Means Clusters")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.colorbar(label="Cluster")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "corrected_pca_clusters.png"
)

plt.close()

# ------------------------------------
# 6. Save Results
# ------------------------------------

output_file = (
    OUTPUT_DIR / "pds_kmeans_clustered_corrected.csv"
)

df.to_csv(output_file, index=False)

print("\n======================================")
print("CORRECTED K-MEANS COMPLETED!")
print("======================================")

print("\nSilhouette Scores:", scores)
print("Selected K:", best_k)
print("Saved:", output_file)
