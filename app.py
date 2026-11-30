
import streamlit as st
import pandas as pd
import plotly.express as px
import folium

from streamlit_folium import st_folium
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Telangana PDS Analytics",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "outputs" / "dashboard" /
    "telangana_pds_dashboard_data.csv"
)

PERSONA_COLORS = {
    "Moderate Activity Shops": "blue",
    "High Distribution Shops": "green",
    "Low Activity Shops": "orange",
    "High Volatility Shops": "red"
}

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)

    # Convert numeric columns
    numeric_columns = [
        "distCode", "shopNo", "year",
        "transactionMonth", "noOfTrans",
        "riceAfsc", "riceFsc", "riceAap",
        "wheat", "otherShopTransCnt",
        "latitude", "longitude", "cluster",
        "dbscan_cluster"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

    # Calculate total rice from original transaction fields
    rice_columns = ["riceAfsc", "riceFsc", "riceAap"]

    df["totalRice"] = (
        df[rice_columns].fillna(0).sum(axis=1)
    )

    return df


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📊 Telangana Public Distribution System Analytics")

st.markdown(
    "### Fair Price Shop Performance Clustering & Anomaly Profiling"
)

st.caption(
    "Data-driven analysis of Telangana PDS transaction records (2023–2025)"
)

if not DATA_FILE.exists():
    st.error(f"Dashboard dataset not found: {DATA_FILE}")
    st.stop()

df = load_data()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("🔎 Dashboard Filters")

districts = sorted(
    df["distName"].dropna().unique().tolist()
)

selected_districts = st.sidebar.multiselect(
    "Select District",
    options=districts,
    default=districts
)

years = sorted(
    df["year"].dropna().astype(int).unique().tolist()
)

selected_years = st.sidebar.multiselect(
    "Select Year",
    options=years,
    default=years
)

filtered = df[
    df["distName"].isin(selected_districts) &
    df["year"].isin(selected_years)
].copy()

if filtered.empty:
    st.warning("No records found for the selected filters.")
    st.stop()

# --------------------------------------------------
# KPI METRICS
# --------------------------------------------------

st.subheader("📌 Overall Performance")

total_records = len(filtered)

total_shops = filtered["shopNo"].nunique()

total_transactions = filtered["noOfTrans"].sum()

total_anomalies = (
    filtered["dbscan_cluster"] == -1
).sum()

valid_coordinates = filtered.dropna(
    subset=["latitude", "longitude"]
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Shop Records", f"{total_records:,}")
c2.metric("Unique FPS Shops", f"{total_shops:,}")
c3.metric("Total Transactions", f"{total_transactions:,.0f}")
c4.metric("Potential Anomalies", f"{total_anomalies:,}")

st.divider()

# --------------------------------------------------
# CLUSTER PERSONA DISTRIBUTION
# --------------------------------------------------

st.subheader("🏪 Shop Performance Personas")

persona_counts = (
    filtered["cluster_persona"]
    .value_counts()
    .reset_index()
)

persona_counts.columns = ["Persona", "Records"]

col1, col2 = st.columns(2)

with col1:
    fig = px.bar(
        persona_counts,
        x="Persona",
        y="Records",
        color="Persona",
        title="K-Means Cluster Distribution",
        text="Records"
    )

    fig.update_layout(
        xaxis_title="Shop Persona",
        yaxis_title="Number of Records",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.pie(
        persona_counts,
        names="Persona",
        values="Records",
        title="Persona Percentage Distribution",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# YEAR-WISE TRANSACTION SNAPSHOTS
# --------------------------------------------------

st.subheader("📈 Year-wise Transaction Comparison")

year_summary = (
    filtered.groupby("year", as_index=False)
    .agg(
        total_transactions=("noOfTrans", "sum"),
        total_rice=("totalRice", "sum"),
        total_wheat=("wheat", "sum")
    )
)

fig = px.bar(
    year_summary,
    x="year",
    y="total_transactions",
    title="Total Transactions by Year",
    text_auto=".2s"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "These are yearly snapshot comparisons, not monthly time-series trends."
)

# --------------------------------------------------
# DBSCAN ANOMALY ANALYSIS
# --------------------------------------------------

st.subheader("🚨 DBSCAN Anomaly Analysis")

anomaly_summary = (
    filtered["dbscan_cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

anomaly_summary.columns = ["DBSCAN Label", "Records"]

anomaly_summary["Category"] = anomaly_summary[
    "DBSCAN Label"
].apply(
    lambda x: "Potential Anomaly / Noise" if x == -1
    else f"Cluster {int(x)}"
)

fig = px.bar(
    anomaly_summary,
    x="Category",
    y="Records",
    color="Category",
    title="DBSCAN Cluster and Noise Distribution",
    text="Records"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# GEOGRAPHICAL MAP
# --------------------------------------------------

st.subheader("🗺️ Telangana FPS Shop Cluster Map")

st.write(
    f"Valid GPS records in current filters: {len(valid_coordinates):,}"
)

if not valid_coordinates.empty:

    # Limit map markers for browser performance
    map_data = valid_coordinates.copy()

    if len(map_data) > 3000:
        map_data = map_data.sample(
            n=3000,
            random_state=42
        )

    telangana_map = folium.Map(
        location=[17.8, 79.0],
        zoom_start=7,
        tiles="CartoDB positron"
    )

    for _, row in map_data.iterrows():

        persona = row["cluster_persona"]

        color = PERSONA_COLORS.get(
            persona, "gray"
        )

        anomaly_text = (
            "Potential Anomaly"
            if row["dbscan_cluster"] == -1
            else "Normal DBSCAN classification"
        )

        popup_text = f"""
        <b>Shop No:</b> {row['shopNo']}<br>
        <b>District:</b> {row['distName']}<br>
        <b>Year:</b> {int(row['year'])}<br>
        <b>Persona:</b> {persona}<br>
        <b>Transactions:</b> {row['noOfTrans']}<br>
        <b>DBSCAN:</b> {anomaly_text}
        """

        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=folium.Popup(
                popup_text,
                max_width=300
            ),
            tooltip=f"Shop {row['shopNo']}"
        ).add_to(telangana_map)

    st_folium(
        telangana_map,
        use_container_width=True,
        height=550
    )

    st.caption(
        "Map displays up to 3,000 sampled valid GPS records. "
        "Colors represent K-Means personas."
    )

else:
    st.warning("No valid GPS coordinates for the selected filters.")

# --------------------------------------------------
# SHOP SEARCH AND CLUSTER COMPARISON
# --------------------------------------------------

st.subheader("🔍 Individual FPS Shop Analysis")

shop_input = st.text_input(
    "Enter Shop Number",
    placeholder="Example: 1901001"
)

if shop_input.strip():

    shop_data = df[
        df["shopNo"].astype("Int64").astype(str)
        == shop_input.strip()
    ].copy()

    if shop_data.empty:
        st.warning("Shop number not found in the dataset.")

    else:
        shop_data = shop_data.sort_values("year")

        st.markdown("### Shop Details")

        st.dataframe(
            shop_data[
                [
                    "shopNo",
                    "distName",
                    "year",
                    "noOfTrans",
                    "totalRice",
                    "wheat",
                    "cluster_persona",
                    "dbscan_cluster"
                ]
            ],
            use_container_width=True
        )

        # Compare selected shop with its cluster average
        selected_cluster = int(
            shop_data.iloc[-1]["cluster"]
        )

        comparison_year = int(
            shop_data.iloc[-1]["year"]
        )

        shop_cluster_data = filtered[
            (filtered["cluster"] == selected_cluster) &
            (filtered["year"] == comparison_year)
        ]

        shop_row = shop_data.iloc[-1]

        metrics = [
            ("noOfTrans", "Transactions"),
            ("totalRice", "Total Rice"),
            ("wheat", "Wheat"),
            ("otherShopTransCnt", "Other Shop Transactions")
        ]

        comparison_rows = []

        for column, label in metrics:

            cluster_average = shop_cluster_data[
                column
            ].mean()

            comparison_rows.append({
                "Metric": label,
                "Selected Shop": shop_row[column],
                "Cluster Average": cluster_average
            })

        comparison_df = pd.DataFrame(comparison_rows)

        st.markdown(
            f"### Shop vs Cluster {selected_cluster} Average "
            f"({comparison_year})"
        )

        st.dataframe(
            comparison_df.round(2),
            use_container_width=True
        )

        st.caption(
            "Comparison uses the latest available year for this shop "
            "and the currently filtered records in the same cluster."
        )

# --------------------------------------------------
# DATA TABLE
# --------------------------------------------------

st.divider()

st.subheader("📋 Filtered PDS Dataset")

st.dataframe(
    filtered.head(1000),
    use_container_width=True
)

st.caption(
    f"Showing first 1,000 of {len(filtered):,} filtered records."
)

st.success("Telangana PDS Analytics Dashboard Loaded Successfully!")
