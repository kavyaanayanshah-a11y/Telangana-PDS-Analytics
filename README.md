# Telangana PDS Analytics
### Multi-Dimensional Fair Price Shop Performance Clustering and Anomaly Profiling

## 📌 Project Overview

The **Telangana PDS Analytics** project analyzes Public Distribution System (PDS) data from Telangana for 2023, 2024, and 2025.

The project focuses on understanding Fair Price Shop (FPS) distribution patterns, identifying different shop activity groups, detecting unusual transaction patterns, and presenting insights through an interactive Streamlit dashboard.

It uses data analysis and unsupervised machine learning techniques to explore shop-level transaction behavior.

## 🎯 Project Objectives

- Analyze Telangana PDS transaction data from 2023–2025.
- Integrate transaction, ration card status, and FPS location datasets.
- Perform data validation, cleaning, and exploratory data analysis.
- Engineer meaningful features for shop-level analysis.
- Group Fair Price Shops using K-Means clustering.
- Identify unusual transaction patterns using DBSCAN.
- Visualize clusters using Principal Component Analysis (PCA).
- Develop an interactive dashboard for exploring shop performance and anomalies.

## 📂 Datasets

The project uses three datasets:

1. **PDS Transaction Data** – Monthly transaction and commodity distribution information.
2. **Ration Card Status Data** – Ration card-related information.
3. **Fair Price Shop Location Data** – FPS details, including district and geographical coordinates.

**Study Period:** 2023, 2024, and 2025.

**Data note:** The available yearly transaction datasets represent different monthly snapshots: November 2023, December 2024, and May 2025. Therefore, the analysis does not treat these records as a continuous monthly time series. Utilization comparisons are restricted to matching-month records where appropriate.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- K-Means Clustering
- DBSCAN
- PCA
- Streamlit
- Plotly
- Folium
- Streamlit-Folium
- Joblib

## ⚙️ Project Workflow

1. **Data Collection:** Collect transaction, ration card status, and FPS location datasets.
2. **Data Validation:** Check missing values, duplicate records, data types, and yearly records.
3. **Data Integration:** Combine datasets to create an integrated PDS dataset.
4. **Exploratory Data Analysis:** Analyze district-wise distribution, transaction patterns, and commodity distribution.
5. **Feature Engineering:** Create features such as total rice, utilization ratio, and transaction volatility.
6. **K-Means Clustering:** Group shops into four transaction activity clusters.
7. **DBSCAN Anomaly Detection:** Identify records with unusual transaction patterns.
8. **PCA Visualization:** Reduce feature dimensions for cluster visualization.
9. **Dashboard Development:** Build an interactive Streamlit dashboard.

## 🤖 Machine Learning Results

### K-Means Clustering

The final K-Means model uses four clusters.

| Cluster | Shop Activity Persona | Records |
|---|---|---:|
| 0 | Moderate Activity Shops | 25,699 |
| 1 | High Distribution Shops | 3,810 |
| 2 | Low Activity Shops | 20,992 |
| 3 | High Volatility Shops | 1,215 |
| **Total** | | **51,716
