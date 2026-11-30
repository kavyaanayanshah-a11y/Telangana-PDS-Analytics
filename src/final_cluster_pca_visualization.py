
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "pds_transaction_kmeans_final.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "noOfTrans",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

print("\n======================================")
print("FINAL CLUSTER PCA VISUALIZATION")
print("======================================")

df = pd.read_csv(INPUT_FILE)

X = df[FEATURES]
labels = df["cluster"]

# Fit PCA with 3 components
pca = PCA(n_components=3)
components = pca.fit_transform(X)

print("\nPCA Explained Variance:")
print("PC1:", round(pca.explained_variance_ratio_[0] * 100, 2), "%")
print("PC2:", round(pca.explained_variance_ratio_[1] * 100, 2), "%")
print("PC3:", round(pca.explained_variance_ratio_[2] * 100, 2), "%")

print(
    "Total 3D Explained Variance:",
    round(pca.explained_variance_ratio_.sum() * 100, 2),
    "%"
)

# Save PCA coordinates
pca_df = pd.DataFrame(
    components,
    columns=["PC1", "PC2", "PC3"]
)

pca_df["cluster"] = labels.values

pca_df.to_csv(
    OUTPUT_DIR / "final_cluster_pca_coordinates.csv",
    index=False
)

# Sample records for plotting
plot_df = pca_df.sample(
    n=min(10000, len(pca_df)),
    random_state=42
)

# 2D PCA plot
plt.figure(figsize=(10, 7))

for cluster_id in sorted(plot_df["cluster"].unique()):
    subset = plot_df[plot_df["cluster"] == cluster_id]

    plt.scatter(
        subset["PC1"],
        subset["PC2"],
        label=f"Cluster {cluster_id}",
        alpha=0.5,
        s=12
    )

plt.title("Final K-Means Clusters - PCA 2D")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_cluster_pca_2d.png",
    dpi=300
)

plt.close()

# 3D PCA plot
fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")

for cluster_id in sorted(plot_df["cluster"].unique()):
    subset = plot_df[plot_df["cluster"] == cluster_id]

    ax.scatter(
        subset["PC1"],
        subset["PC2"],
        subset["PC3"],
        label=f"Cluster {cluster_id}",
        alpha=0.5,
        s=10
    )

ax.set_title("Final K-Means Clusters - PCA 3D")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_cluster_pca_3d.png",
    dpi=300
)

plt.close()

print("\nSaved: final_cluster_pca_coordinates.csv")
print("Saved: final_cluster_pca_2d.png")
print("Saved: final_cluster_pca_3d.png")

print("\nPCA Visualization Completed!")
