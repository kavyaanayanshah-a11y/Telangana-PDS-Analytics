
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
    "transaction_clustering_ready.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("TRANSACTION-BASED K-MEANS")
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

# Elbow Method
inertias = []

print("\nElbow Method:")

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X)
    inertias.append(model.inertia_)

    print(f"K={k}, Inertia={model.inertia_:.2f}")

# Silhouette Scores
print("\nSilhouette Scores:")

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
        sample_size=5000,
        random_state=42
    )

    print(f"K={k}, Silhouette={score:.4f}")

# Final KMeans Model
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df["kmeans_cluster"] = kmeans.fit_predict(X)

joblib.dump(
    kmeans,
    OUTPUT_DIR / "transaction_kmeans_model.pkl"
)

print("\nCluster Distribution:")
print(df["kmeans_cluster"].value_counts().sort_index())

# Cluster profiles in scaled units
profile = (
    df.groupby("kmeans_cluster")[features]
    .mean()
    .round(3)
)

print("\nCluster Profiles:")
print(profile)

profile.to_csv(
    OUTPUT_DIR / "transaction_cluster_profile_scaled.csv"
)

# PCA visualization
pca = PCA(n_components=2)
pca_values = pca.fit_transform(X)

df["PCA1"] = pca_values[:, 0]
df["PCA2"] = pca_values[:, 1]

plt.figure(figsize=(10, 7))

plt.scatter(
    df["PCA1"],
    df["PCA2"],
    c=df["kmeans_cluster"],
    cmap="viridis",
    s=8,
    alpha=0.5
)

plt.title("Transaction-Based K-Means Clusters")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.colorbar(label="Cluster")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "transaction_kmeans_clusters.png"
)

plt.close()

# Save final dataset
df.to_csv(
    OUTPUT_DIR / "pds_transaction_kmeans_clustered.csv",
    index=False
)

print("\nPCA Explained Variance:",
      round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

print("\nSaved:")
print("transaction_kmeans_model.pkl")
print("transaction_cluster_profile_scaled.csv")
print("transaction_kmeans_clusters.png")
print("pds_transaction_kmeans_clustered.csv")

print("\nTransaction-Based K-Means Completed!")
