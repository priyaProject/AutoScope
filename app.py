import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import streamlit as st

st.set_page_config(
    page_title="AutoScope | Market Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.utils import load_css

from src.screens import (
    market_overview,
    market_analysis,
    price_prediction,
    explainable_ai,
    market_segmentation,
    pricing_intelligence,
    unusual_vehicles
)

load_css()

# Sidebar
with st.sidebar:

    st.title("🚘 AutoScope")

    st.caption(
        "UK Used Car Market Intelligence"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Market Overview",
            "Market Analysis",
            "Price Prediction",
            "Explainable AI",
            "Market Segmentation",
            "Pricing Intelligence",
            "Unusual Vehicles"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**Powered by Machine Learning**")

    st.caption(
        "Regression • SHAP • PCA • K-Means • "
        "Hierarchical • DBSCAN • t-SNE"
    )

    st.divider()

    st.caption("Historical UK vehicle dataset")

    st.caption("Developed by Latha Priya")

# Page routing
pages = {
    "Market Overview": market_overview,
    "Market Analysis": market_analysis,
    "Price Prediction": price_prediction,
    "Explainable AI": explainable_ai,
    "Market Segmentation": market_segmentation,
    "Pricing Intelligence": pricing_intelligence,
    "Unusual Vehicles": unusual_vehicles
}

try:

    pages[page]()

except FileNotFoundError as error:

    st.error(
        f"Required project artifact not found: {error}"
    )

    st.info(
        "Verify that the previous notebook phases "
        "saved all required datasets and models."
    )

except Exception as error:

    st.error(
        f"Application error: {error}"
    )

    st.exception(error)