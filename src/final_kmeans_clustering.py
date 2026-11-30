
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "clustering" /
    "transaction_clustering_ready.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = OUTPUT_DIR / "final_transaction_kmeans_model.pkl"
OUTPUT_FILE = OUTPUT_DIR / "pds_transaction_kmeans_final.csv"

FEATURES = [
    "noOfTrans",
    "totalRice",
    "wheat",
    "otherShopTransCnt",
    "transaction_volatility"
]

print("\n======================================")
print("FINAL K-MEANS CLUSTERING (K=4)")
print("======================================")

df = pd.read_csv(INPUT_FILE)

X = df[FEATURES]

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["cluster"] = model.fit_predict(X)

score = silhouette_score(
    X,
    df["cluster"],
    sample_size=5000,
    random_state=42
)

print("\nSelected Clusters: 4")
print("Silhouette Score:", round(score, 4))

print("\nCluster Distribution:")
print(df["cluster"].value_counts().sort_index())

df.to_csv(OUTPUT_FILE, index=False)
joblib.dump(model, MODEL_FILE)

print("\nSaved:", OUTPUT_FILE)
print("Saved:", MODEL_FILE)

print("\nFinal K-Means Clustering Completed!")
