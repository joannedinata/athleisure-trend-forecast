import json
import os
import pandas as pd
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Athleisure Micro-Style & Trend Dashboard", layout="wide"
)

# Resolve paths relative to this script so it works both locally and on Streamlit Cloud
APP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))

# Update these folder names if your repo stores outputs elsewhere
DEFAULT_OUT_DIR = (
    os.path.join(APP_DIR, "sample_data")
    if os.path.exists(os.path.join(APP_DIR, "sample_data"))
    else os.path.join(REPO_ROOT, "outputs")
)
DEFAULT_CROPS_DIR = (
    os.path.join(APP_DIR, "sample_crops")
    if os.path.exists(os.path.join(APP_DIR, "sample_crops"))
    else os.path.join(REPO_ROOT, "crops")
)


@st.cache_data
def load_clusters(path):
  if not os.path.exists(path):
    return []
  with open(path, "r", encoding="utf-8") as f:
    return json.load(f)


@st.cache_data
def load_forecasts(path):
  if not os.path.exists(path):
    return pd.DataFrame()
  df = pd.read_csv(path)
  if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
  return df


clusters_data = load_clusters(
    os.path.join(DEFAULT_OUT_DIR, "cluster_assignments.json")
)
forecasts_df = load_forecasts(
    os.path.join(DEFAULT_OUT_DIR, "trend_forecasts.csv")
)
dendro_path = os.path.join(DEFAULT_OUT_DIR, "dendrogram.png")

st.title("Athleisure Micro-Style Clusters & Popularity Forecasts")
st.caption(
    "Visual garment clusters from Fashionpedia + FashionCLIP + Hierarchical"
    " Clustering, paired with SSA + NNAR Google Trends forecasts."
)

# Top KPI summary row
total_crops = len(clusters_data)
unique_clusters = (
    sorted({item["cluster"] for item in clusters_data}) if clusters_data else []
)
keywords = (
    sorted(forecasts_df["keyword"].dropna().unique().tolist())
    if not forecasts_df.empty and "keyword" in forecasts_df.columns
    else []
)

k1, k2, k3 = st.columns(3)
k1.metric("Clustered Garments", total_crops)
k2.metric("Micro-Style Clusters", len(unique_clusters))
k3.metric("Tracked Keywords", len(keywords))

# Sidebar filters
st.sidebar.header("Filters")
selected_cluster = st.sidebar.selectbox(
    "Select Cluster",
    options=["All"] + [str(c) for c in unique_clusters],
)
selected_keyword = st.sidebar.selectbox(
    "Select Trend Keyword",
    options=keywords if keywords else ["No forecast data loaded"],
)
show_raw = st.sidebar.checkbox("Show Raw Google Trends Line", value=True)
show_denoised = st.sidebar.checkbox("Show SSA Denoised Line", value=True)

tab1, tab2 = st.tabs(["Micro-Style Clusters", "Trend Forecasts"])

with tab1:
  if not clusters_data:
    st.info(
        "No `cluster_assignments.json` found yet. Add your output file to run"
        " cluster previews."
    )
  else:
    if selected_cluster == "All":
      filtered_items = clusters_data
    else:
      c_int = int(selected_cluster)
      filtered_items = [
          item for item in clusters_data if item["cluster"] == c_int
      ]

    st.subheader(
        f"Cluster View: {selected_cluster} ({len(filtered_items)} items)"
    )

    # Display cropped garment images in a 4-column grid
    max_display = st.slider(
        "Max garments to display", min_value=4, max_value=40, value=12, step=4
    )
    shown_items = filtered_items[:max_display]

    cols_per_row = 4
    for start in range(0, len(shown_items), cols_per_row):
      row_items = shown_items[start : start + cols_per_row]
      cols = st.columns(cols_per_row)
      for col, item in zip(cols, row_items):
        fname = item["filename"]
        img_path = os.path.join(DEFAULT_CROPS_DIR, fname)
        if os.path.exists(img_path):
          col.image(
              Image.open(img_path),
              caption=f"C{item['cluster']}: {fname[-22:]}",
              use_container_width=True,
          )
        else:
          col.write(f"C{item['cluster']}: {fname}")

    if os.path.exists(dendro_path):
      st.divider()
      st.subheader("Hierarchical Clustering Dendrogram")
      st.image(dendro_path, use_container_width=True)

with tab2:
  if forecasts_df.empty or selected_keyword not in keywords:
    st.info(
        "No `trend_forecasts.csv` found yet. Add your forecast CSV to plot"
        " historical and predicted trends."
    )
  else:
    kw_df = forecasts_df[forecasts_df["keyword"] == selected_keyword].sort_values(
        "date"
    )
    st.subheader(f"Popularity Trajectory: {selected_keyword}")

    chart_df = pd.DataFrame({"date": kw_df["date"]}).set_index("date")
    if show_raw and "raw_interest" in kw_df.columns:
      chart_df["Raw Interest"] = kw_df["raw_interest"].values
    if show_denoised and "denoised_interest" in kw_df.columns:
      chart_df["SSA Denoised"] = kw_df["denoised_interest"].values
    if "forecast_interest" in kw_df.columns:
      chart_df["NNAR Forecast"] = kw_df["forecast_interest"].values

    st.line_chart(chart_df)

    st.subheader("Forecast & Series Table")
    st.dataframe(kw_df.reset_index(drop=True), use_container_width=True)
