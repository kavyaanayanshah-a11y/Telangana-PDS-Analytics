
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "transaction_clustering_ready.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"

print("\n======================================")
print("K-MEANS MODEL COMPARISON")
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

results = []

for k in [4, 5]:

    print(f"\nEvaluating K={k}...")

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

    sizes = pd.Series(labels).value_counts().sort_index()

    results.append({
        "k": k,
        "silhouette_score": round(score, 4),
        "smallest_cluster": int(sizes.min()),
        "largest_cluster": int(sizes.max()),
        "cluster_count": len(sizes)
    })

    print("Silhouette Score:", round(score, 4))
    print("Cluster Sizes:")
    print(sizes.to_string())

comparison = pd.DataFrame(results)

print("\nFinal Model Comparison:")
print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "kmeans_model_comparison.csv",
    index=False
)

print("\nSaved: kmeans_model_comparison.csv")
print("\nModel Comparison Completed!")
