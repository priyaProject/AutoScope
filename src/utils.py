from pathlib import Path
import json
import math

import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models"


@st.cache_data(show_spinner=False)
def load_data(filename):

    return pd.read_csv(DATA_PATH / filename)


@st.cache_data(show_spinner=False)
def load_metadata(filename, folder="models"):

    path = MODEL_PATH if folder == "models" else DATA_PATH

    with open(path / filename, encoding="utf-8") as file:

        return json.load(file)


@st.cache_resource(show_spinner="Loading model...")
def load_model(filename):

    return joblib.load(MODEL_PATH / filename)


def money(value):

    return f"£{value:,.0f}"


def page_header(title, description):

    st.title(title)
    st.caption(description)
    st.divider()


def apply_filters(df, prefix):

    col1, col2, col3 = st.columns(3)

    brands = col1.multiselect(
        "Brand",
        sorted(df["brand"].dropna().unique()),
        key=f"{prefix}_brand"
    )

    fuels = col2.multiselect(
        "Fuel type",
        sorted(df["fuelType"].dropna().unique()),
        key=f"{prefix}_fuel"
    )

    transmissions = col3.multiselect(
        "Transmission",
        sorted(df["transmission"].dropna().unique()),
        key=f"{prefix}_transmission"
    )

    result = df

    if brands:

        result = result[result["brand"].isin(brands)]

    if fuels:

        result = result[result["fuelType"].isin(fuels)]

    if transmissions:

        result = result[
            result["transmission"].isin(transmissions)
        ]

    return result


def vehicle_table(
    df,
    key,
    columns=None,
    filename="vehicles.csv"
):

    search = st.text_input(
        "Search vehicles",
        placeholder="Search brand, model, segment...",
        key=f"{key}_search"
    )

    result = df.copy()

    if search.strip():

        search_columns = [
            column for column in [
                "brand",
                "model",
                "Vehicle_ID",
                "Market Segment",
                "Pricing_Status",
                "Cluster"
            ]
            if column in result.columns
        ]

        if search_columns:

            mask = pd.Series(
                False,
                index=result.index
            )

            for column in search_columns:

                mask |= (
                    result[column]
                    .astype(str)
                    .str.contains(
                        search,
                        case=False,
                        regex=False,
                        na=False
                    )
                )

            result = result[mask]

    col1, col2 = st.columns(2)

    page_size = col1.selectbox(
        "Rows per page",
        [10, 25, 50, 100],
        index=1,
        key=f"{key}_size"
    )

    total_pages = max(
        1,
        math.ceil(len(result) / page_size)
    )

    page = col2.number_input(
        "Page",
        min_value=1,
        max_value=total_pages,
        value=1,
        key=f"{key}_page_{total_pages}"
    )

    start = (int(page) - 1) * page_size

    end = min(
        start + page_size,
        len(result)
    )

    visible = result.iloc[start:end]

    if columns:

        columns = [
            column for column in columns
            if column in result.columns
        ]

        visible = visible[columns]

    st.caption(
        f"Showing {start + 1 if len(result) else 0}"
        f"–{end} of {len(result):,} records"
    )

    st.dataframe(
        visible,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download filtered CSV",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=f"{key}_download"
    )


def load_css():

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1450px;
        }

        [data-testid="stMetric"] {
            background-color: white;
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #DCE5ED;
            box-shadow: 0 2px 5px rgba(0,0,0,0.03);
        }

        [data-testid="stMetricValue"] {
            font-size: 1.8rem;
            color: #173653;
        }

        [data-testid="stSidebar"] {
            background-color: #E8EEF4;
        }

        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }

        h1, h2, h3 {
            color: #173653;
        }
        </style>
        """,
        unsafe_allow_html=True
    )