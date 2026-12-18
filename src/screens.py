import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import altair as alt

from src.utils import (
    load_data,
    load_metadata,
    page_header,
    money,
    apply_filters,
    vehicle_table
)

from src.predictors import (
    predict_price,
    predict_segment,
    explain_price
)


VEHICLE_COLUMNS = [
    "brand",
    "model",
    "year",
    "price",
    "mileage",
    "fuelType",
    "transmission",
    "mpg",
    "engineSize",
    "tax"
]


# ------------------------------------------
# Common vehicle input component
# ------------------------------------------

def vehicle_inputs(df, prefix):

    col1, col2, col3 = st.columns(3)

    brand = col1.selectbox(
        "Brand",
        sorted(df["brand"].unique()),
        key=f"{prefix}_brand"
    )

    brand_df = df[df["brand"] == brand]

    model = col2.selectbox(
        "Model",
        sorted(brand_df["model"].unique()),
        key=f"{prefix}_model"
    )

    model_df = brand_df[
        brand_df["model"] == model
    ]

    year = col3.selectbox(
        "Manufacturing year",
        sorted(
            model_df["year"].unique(),
            reverse=True
        ),
        key=f"{prefix}_year"
    )

    col4, col5, col6 = st.columns(3)

    transmission = col4.selectbox(
        "Transmission",
        sorted(model_df["transmission"].unique()),
        key=f"{prefix}_transmission"
    )

    fuel_type = col5.selectbox(
        "Fuel type",
        sorted(model_df["fuelType"].unique()),
        key=f"{prefix}_fuel"
    )

    mileage = col6.number_input(
        "Mileage (miles)",
        min_value=0,
        max_value=500000,
        value=30000,
        step=1000,
        key=f"{prefix}_mileage"
    )

    col7, col8, col9 = st.columns(3)

    engine_size = col7.number_input(
        "Engine size (L)",
        min_value=0.0,
        max_value=10.0,
        value=1.5,
        step=0.1,
        key=f"{prefix}_engine"
    )

    mpg = col8.number_input(
        "Fuel efficiency (MPG)",
        min_value=0.0,
        max_value=500.0,
        value=50.0,
        step=1.0,
        key=f"{prefix}_mpg"
    )

    tax = col9.number_input(
        "Annual tax (£)",
        min_value=0,
        max_value=5000,
        value=145,
        step=5,
        key=f"{prefix}_tax"
    )

    vehicle = {
        "brand": brand,
        "model": model,
        "year": int(year),
        "transmission": transmission,
        "fuelType": fuel_type,
        "mileage": mileage,
        "engineSize": engine_size,
        "mpg": mpg,
        "tax": tax
    }

    matching = model_df[
        (model_df["year"] == year)
        & (model_df["fuelType"] == fuel_type)
        & (model_df["transmission"] == transmission)
    ]

    if matching.empty:

        st.warning(
            "This specification combination was not "
            "observed in the dataset. Predictions may "
            "be less reliable."
        )

    return vehicle


# ------------------------------------------
# Screen 1: Market Overview
# ------------------------------------------

def market_overview():

    page_header(
        "Market Overview",
        "Explore historical UK used car listings."
    )

    df = load_data(
        "feature_engineered_cars.csv"
    )

    overview = load_metadata(
        "market_overview.json",
        folder="data"
    )

    filtered = apply_filters(df, "overview")

    if filtered.empty:

        st.info("No vehicles match the filters.")
        return

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Vehicle Listings",
        f"{len(filtered):,}"
    )

    col2.metric(
        "Brands",
        filtered["brand"].nunique()
    )

    col3.metric(
        "Vehicle Models",
        filtered[
            ["brand", "model"]
        ].drop_duplicates().shape[0]
    )

    col4.metric(
        "Median Price",
        money(filtered["price"].median())
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Average Price",
        money(filtered["price"].mean())
    )

    col2.metric(
        "Average Mileage",
        f"{filtered['mileage'].mean():,.0f} mi"
    )

    col3.metric(
        "Average MPG",
        f"{filtered['mpg'].mean():.1f}"
    )

    col4.metric(
        "Average Vehicle Age",
        f"{filtered['car_age'].mean():.1f} yrs"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Listings by Brand")

        brand_counts = (
            filtered["brand"]
            .value_counts()
            .rename("Listings")
        )

        st.bar_chart(brand_counts)

    with right:

        st.subheader("Fuel Type Distribution")

        fuel_counts = (
            filtered["fuelType"]
            .value_counts()
            .rename("Listings")
            .reset_index()
        )

        chart = alt.Chart(fuel_counts).mark_arc(
            innerRadius=65
        ).encode(
            theta="Listings:Q",
            color="fuelType:N",
            tooltip=["fuelType", "Listings"]
        ).properties(height=320)

        st.altair_chart(
            chart,
            use_container_width=True
        )

    st.subheader("Vehicle Listings by Year")

    yearly = (
        filtered.groupby("year")
        .size()
        .rename("Listings")
    )

    st.line_chart(yearly)

    st.subheader("Market Intelligence")

    st.info(
        "Recommended clustering algorithm: "
        + overview["recommended_clustering_algorithm"]
    )

    st.caption(
        "Listing counts represent dataset composition, "
        "not confirmed vehicle sales or market demand."
    )

    st.subheader("Explore Vehicle Listings")

    vehicle_table(
        filtered,
        "overview_table",
        VEHICLE_COLUMNS,
        "market_listings.csv"
    )


# ------------------------------------------
# Screen 2: Market Analysis
# ------------------------------------------

def market_analysis():

    page_header(
        "Market Analysis",
        "Compare vehicle characteristics and listing prices."
    )

    df = load_data(
        "feature_engineered_cars.csv"
    )

    filtered = apply_filters(df, "analysis")

    if filtered.empty:

        st.info("No vehicles match the filters.")
        return

    min_price = int(df["price"].min())
    max_price = int(df["price"].max())

    price_range = st.slider(
        "Listing price range (£)",
        min_price,
        max_price,
        (min_price, max_price)
    )

    filtered = filtered[
        filtered["price"].between(*price_range)
    ]

    if filtered.empty:

        st.info("No vehicles in this price range.")
        return

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Matching Vehicles",
        f"{len(filtered):,}"
    )

    col2.metric(
        "Median Price",
        money(filtered["price"].median())
    )

    col3.metric(
        "Average Mileage",
        f"{filtered['mileage'].mean():,.0f}"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Median Price by Brand")

        st.bar_chart(
            filtered.groupby("brand")["price"]
            .median()
            .sort_values(ascending=False)
        )

    with right:

        st.subheader("Median Price by Fuel Type")

        st.bar_chart(
            filtered.groupby("fuelType")["price"]
            .median()
        )

    left, right = st.columns(2)

    with left:

        st.subheader("Price Distribution")

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.hist(
            filtered["price"],
            bins=40,
            color="#347B9F"
        )

        ax.set_xlabel("Listing price (£)")
        ax.set_ylabel("Vehicle count")

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("Mileage vs Price")

        sample = filtered.sample(
            min(3000, len(filtered)),
            random_state=42
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.scatter(
            sample["mileage"],
            sample["price"],
            s=8,
            alpha=0.4
        )

        ax.set_xlabel("Mileage")
        ax.set_ylabel("Price (£)")

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Brand Performance Summary")

    summary = filtered.groupby("brand").agg(
        Listings=("price", "size"),
        Median_Price=("price", "median"),
        Average_Mileage=("mileage", "mean"),
        Average_MPG=("mpg", "mean")
    ).round(2)

    st.dataframe(
        summary,
        use_container_width=True
    )

    vehicle_table(
        filtered,
        "analysis_table",
        VEHICLE_COLUMNS,
        "market_analysis.csv"
    )


# ------------------------------------------
# Screen 3: Price Prediction
# ------------------------------------------

def price_prediction():

    page_header(
        "Vehicle Price Prediction",
        "Estimate a vehicle's historical listing price."
    )

    df = load_data(
        "feature_engineered_cars.csv"
    )

    metadata = load_metadata(
        "price_model_metadata.json"
    )

    st.caption(
        f"Prediction model: {metadata['model_name']}"
    )

    vehicle = vehicle_inputs(df, "price")

    actual_price = st.number_input(
        "Optional listing price for comparison (£)",
        min_value=0,
        value=0,
        step=500
    )

    if st.button(
        "Predict Vehicle Price",
        type="primary",
        use_container_width=True
    ):

        try:

            prediction = predict_price(vehicle)

            st.session_state["price_result"] = {
                "vehicle": vehicle,
                "prediction": prediction,
                "actual_price": actual_price
            }

        except Exception as error:

            st.error(str(error))

    result = st.session_state.get("price_result")

    if result:

        if (
            result["vehicle"] != vehicle
            or result["actual_price"] != actual_price
        ):

            st.info(
                "Inputs changed. Click Predict again "
                "to update the result."
            )

            return

        prediction = result["prediction"]

        st.divider()

        col1, col2 = st.columns(2)

        col1.metric(
            "Estimated Listing Price",
            money(prediction)
        )

        mae = metadata["metrics"]["Test MAE"]

        col2.metric(
            "Model Test MAE",
            money(mae)
        )

        if actual_price > 0:

            difference = actual_price - prediction

            threshold = max(
                prediction * 0.10,
                mae
            )

            st.metric(
                "Listing Price Difference",
                f"£{difference:,.0f}"
            )

            if difference > threshold:

                st.warning(
                    "Above model estimate. Review comparable "
                    "listings and vehicle condition."
                )

            elif difference < -threshold:

                st.info(
                    "Below model estimate. Investigate the "
                    "vehicle condition and listing details."
                )

            else:

                st.success(
                    "Listing price is within model tolerance."
                )

        st.caption(
            "MAE represents average historical prediction "
            "error, not an individual confidence interval."
        )

        st.warning(
            "This model is based on historical data with "
            "a 2020 reference year. It does not estimate "
            "current UK market prices."
        )


# ------------------------------------------
# Screen 4: Explainable AI
# ------------------------------------------

def explainable_ai():

    page_header(
        "Explainable AI",
        "Understand how vehicle features influence predictions."
    )

    df = load_data(
        "feature_engineered_cars.csv"
    )

    tab1, tab2 = st.tabs([
        "Global Feature Importance",
        "Individual Prediction Explanation"
    ])

    with tab1:

        st.subheader("Global SHAP Analysis")

        st.caption(
            "Previously calculated SHAP results from "
            "the model development notebook."
        )

        if st.button("Load Saved Global Analysis"):

            try:

                importance = load_data(
                    "shap_grouped_importance.csv"
                )

                st.dataframe(
                    importance,
                    hide_index=True,
                    use_container_width=True
                )

                st.warning(
                    "Saved global SHAP results should be "
                    "validated against the final model "
                    "before publication."
                )

            except Exception as error:

                st.error(str(error))

    with tab2:

        vehicle = vehicle_inputs(
            df,
            "explain"
        )

        if st.button(
            "Explain Prediction",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Calculating SHAP contributions..."
                ):

                    result = explain_price(vehicle)

                col1, col2 = st.columns(2)

                col1.metric(
                    "Base Price",
                    money(result["Base Value"])
                )

                col2.metric(
                    "Predicted Price",
                    money(result["Prediction"])
                )

                contributions = result[
                    "Contributions"
                ]

                top = contributions.head(15).sort_values(
                    "Contribution"
                )

                colors = [
                    "#16866B" if value >= 0
                    else "#C84B4B"
                    for value in top["Contribution"]
                ]

                fig, ax = plt.subplots(
                    figsize=(10, 6)
                )

                ax.barh(
                    top["Feature"],
                    top["Contribution"],
                    color=colors
                )

                ax.axvline(
                    0,
                    color="black",
                    linewidth=0.8
                )

                ax.set_xlabel(
                    "Contribution to predicted price (£)"
                )

                st.pyplot(fig)
                plt.close(fig)

                st.dataframe(
                    contributions.round(2),
                    hide_index=True,
                    use_container_width=True
                )

                st.success(
                    "SHAP reconstruction check passed."
                )

            except Exception as error:

                st.error(str(error))


# ------------------------------------------
# Screen 5: Market Segmentation
# ------------------------------------------

def market_segmentation():

    page_header(
        "Market Segmentation",
        "Explore vehicle groups using unsupervised learning."
    )

    metadata = load_metadata(
        "final_clustering_metadata.json"
    )

    algorithms = [
        "K-Means",
        "Hierarchical",
        "DBSCAN"
    ]

    algorithm = st.selectbox(
        "Clustering algorithm",
        algorithms,
        index=algorithms.index(
            metadata["recommended_algorithm"]
        )
    )

    keys = {
        "K-Means": "kmeans",
        "Hierarchical": "hierarchical",
        "DBSCAN": "dbscan"
    }

    columns = {
        "K-Means": "KMeans_Cluster",
        "Hierarchical": "Hierarchical_Cluster",
        "DBSCAN": "DBSCAN_Cluster"
    }

    key = keys[algorithm]

    algorithm_metadata = load_metadata(
        f"{key}_metadata.json"
    )

    profiles = load_data(
        f"{key}_cluster_profiles.csv"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Cluster Visualization",
        "Segment Profiles",
        "Predict Vehicle Segment",
        "Algorithm Comparison"
    ])

    with tab1:

        visualization = st.radio(
            "Visualization method",
            ["PCA", "t-SNE"],
            horizontal=True
        )

        df = load_data(
            "tsne_vehicle_dataset.csv"
        )

        cluster_column = columns[algorithm]

        x_column, y_column = (
            ("PC1", "PC2")
            if visualization == "PCA"
            else ("TSNE1", "TSNE2")
        )

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        for cluster in sorted(
            df[cluster_column].unique()
        ):

            subset = df[
                df[cluster_column] == cluster
            ]

            color = (
                "#808080"
                if cluster == -1
                else plt.cm.tab20(int(cluster) % 20)
            )

            ax.scatter(
                subset[x_column],
                subset[y_column],
                color=color,
                s=10,
                alpha=0.6,
                label=(
                    "Noise"
                    if cluster == -1
                    else f"Cluster {cluster}"
                )
            )

        ax.set_xlabel(x_column)
        ax.set_ylabel(y_column)

        ax.legend(
            fontsize=8,
            loc="best"
        )

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            f"Visualization sample: {len(df):,} vehicles."
        )

        if visualization == "t-SNE":

            st.caption(
                "t-SNE is for neighborhood visualization, "
                "not new vehicle prediction."
            )

    with tab2:

        st.metric(
            "Number of Clusters",
            algorithm_metadata["number_of_clusters"]
        )

        if "Cluster" in profiles.columns:

            profiles["Market Segment"] = (
                profiles["Cluster"]
                .astype(str)
                .map(
                    algorithm_metadata["segment_mapping"]
                )
            )

        st.dataframe(
            profiles.round(2),
            hide_index=True,
            use_container_width=True
        )

        if {
            "Market Segment",
            "Total_Vehicles"
        }.issubset(profiles.columns):

            st.bar_chart(
                profiles.set_index(
                    "Market Segment"
                )["Total_Vehicles"]
            )

        st.download_button(
            "Download Segment Profiles",
            profiles.to_csv(index=False),
            "segment_profiles.csv",
            "text/csv"
        )

    with tab3:

        df = load_data(
            "feature_engineered_cars.csv"
        )

        vehicle = vehicle_inputs(
            df,
            "segment"
        )

        if st.button(
            "Predict Market Segment",
            type="primary"
        ):

            try:

                result = predict_segment(
                    vehicle,
                    algorithm
                )

                st.success(
                    result["Market Segment"]
                )

                st.metric(
                    "Cluster",
                    result["Cluster"]
                )

                st.write(
                    "Algorithm:",
                    result["Algorithm"]
                )

                st.caption(
                    result["Assignment Method"]
                )

            except Exception as error:

                st.error(str(error))

    with tab4:

        comparison = load_data(
            "final_clustering_comparison.csv"
        )

        st.dataframe(
            comparison.round(4),
            hide_index=True,
            use_container_width=True
        )

        st.info(
            "Recommended algorithm: "
            + metadata["recommended_algorithm"]
        )

        metric = st.selectbox(
            "Comparison metric",
            [
                "Silhouette Score",
                "Davies-Bouldin Index",
                "Calinski-Harabasz Score",
                "Coverage (%)"
            ]
        )

        st.bar_chart(
            comparison.set_index("Algorithm")[metric]
        )

        st.caption(
            "These are internal clustering metrics "
            "calculated using a common evaluation sample."
        )


# ------------------------------------------
# Screen 6: Pricing Intelligence
# ------------------------------------------

def pricing_intelligence():

    page_header(
        "Pricing Intelligence",
        "Identify historical listings requiring pricing review."
    )

    df = load_data(
        "final_vehicle_pricing_intelligence.csv"
    )

    summary = load_data(
        "final_pricing_summary.csv"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Evaluated Listings",
        f"{len(df):,}"
    )

    col2.metric(
        "Above Estimate",
        f"{(df['Pricing_Status'] == 'Above Model Estimate').sum():,}"
    )

    col3.metric(
        "Below Estimate",
        f"{(df['Pricing_Status'] == 'Below Model Estimate').sum():,}"
    )

    col4.metric(
        "Within Tolerance",
        f"{(df['Pricing_Status'] == 'Within Model Tolerance').sum():,}"
    )

    st.subheader("Pricing Assessment")

    st.bar_chart(
        summary.set_index(
            "Pricing_Status"
        )["Total_Vehicles"]
    )

    status = st.multiselect(
        "Pricing status",
        sorted(df["Pricing_Status"].unique())
    )

    filtered = df

    if status:

        filtered = filtered[
            filtered["Pricing_Status"].isin(status)
        ]

    if "brand" in filtered.columns:

        brands = st.multiselect(
            "Brand",
            sorted(df["brand"].unique())
        )

        if brands:

            filtered = filtered[
                filtered["brand"].isin(brands)
            ]

    st.subheader("Vehicle Pricing Review")

    vehicle_table(
        filtered,
        "pricing_table",
        [
            "brand",
            "model",
            "year",
            "Actual_Price",
            "Predicted_Price",
            "Price_Difference",
            "Price_Difference_Percentage",
            "Pricing_Status",
            "Pricing_Recommendation"
        ],
        "pricing_intelligence.csv"
    )

    st.caption(
        "Pricing flags are model-based review suggestions, "
        "not verified overpricing or profit opportunities."
    )


# ------------------------------------------
# Screen 7: Unusual Vehicles
# ------------------------------------------

def unusual_vehicles():

    page_header(
        "Unusual Vehicle Analysis",
        "Investigate uncommon vehicle characteristics using DBSCAN."
    )

    df = load_data(
        "final_unusual_vehicles.csv"
    )

    overview = load_metadata(
        "market_overview.json",
        folder="data"
    )

    summary = load_data(
        "final_brand_noise_summary.csv"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Vehicle Listings",
        f"{overview['total_vehicles']:,}"
    )

    col2.metric(
        "Unusual Vehicles",
        f"{len(df):,}"
    )

    col3.metric(
        "Unusual Vehicle Rate",
        f"{overview['unusual_vehicle_percentage']:.2f}%"
    )

    st.subheader("Unusual Vehicle Rate by Brand")

    st.bar_chart(
        summary.set_index(
            "brand"
        )["Unusual Vehicle Rate (%)"]
    )

    filtered = apply_filters(
        df,
        "unusual"
    )

    st.subheader("Vehicles Requiring Review")

    vehicle_table(
        filtered,
        "unusual_table",
        VEHICLE_COLUMNS + [
            "Assignment Method",
            "Review_Recommendation"
        ],
        "unusual_vehicles.csv"
    )

    st.info(
        "DBSCAN noise indicates uncommon vehicle "
        "characteristics. It does not establish fraud, "
        "incorrect pricing or poor vehicle condition."
    )