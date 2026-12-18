import numpy as np
import pandas as pd

from scipy import sparse
from threadpoolctl import threadpool_limits

from src.utils import load_model, load_metadata


def prepare_vehicle(vehicle):

    vehicle = vehicle.copy()

    year = int(vehicle["year"])

    if not 1970 <= year <= 2020:

        raise ValueError(
            "Vehicle year must be between 1970 and 2020."
        )

    vehicle["brand"] = vehicle["brand"].strip()

    vehicle["model"] = vehicle["model"].strip().upper()

    vehicle["car_age"] = 2020 - year

    vehicle["annual_mileage"] = (
        vehicle["mileage"]
        / max(vehicle["car_age"], 1)
    )

    if vehicle["mpg"] < 10:

        vehicle["mpg"] = np.nan

    if (
        vehicle["engineSize"] == 0
        and vehicle["fuelType"] in [
            "Petrol", "Diesel", "Hybrid"
        ]
    ):

        vehicle["engineSize"] = np.nan

    return pd.DataFrame([vehicle])


def predict_price(vehicle):

    metadata = load_metadata(
        "price_model_metadata.json"
    )

    model = load_model(
        "car_price_predictor.pkl"
    )

    input_df = prepare_vehicle(vehicle)

    input_df = input_df[
        metadata["input_features"]
    ]

    with threadpool_limits(limits=1):

        prediction = float(
            model.predict(input_df)[0]
        )

    if not np.isfinite(prediction) or prediction <= 0:

        raise ValueError(
            "The model returned an invalid price estimate."
        )

    return prediction


def predict_segment(vehicle, algorithm):

    algorithm_keys = {
        "K-Means": "kmeans",
        "Hierarchical": "hierarchical",
        "DBSCAN": "dbscan"
    }

    key = algorithm_keys[algorithm]

    metadata = load_metadata(
        f"{key}_metadata.json"
    )

    input_df = prepare_vehicle(vehicle)

    features = metadata["clustering_features"]

    input_df = input_df[features]

    with threadpool_limits(limits=1):

        if algorithm == "K-Means":

            model = load_model(
                "kmeans_pipeline.pkl"
            )

            cluster = int(
                model.predict(input_df)[0]
            )

            method = "K-Means centroid assignment"

        elif algorithm == "Hierarchical":

            model = load_model(
                "hierarchical_prediction_pipeline.pkl"
            )

            cluster = int(
                model.predict(input_df)[0]
            )

            method = "KNN approximate assignment"

        else:

            bundle = load_model(
                "dbscan_assignment_model.pkl"
            )

            transformed = bundle[
                "pca_pipeline"
            ].transform(input_df)

            distances, indices = bundle[
                "neighbor_model"
            ].kneighbors(transformed)

            distance = float(distances[0, 0])

            nearest_index = int(indices[0, 0])

            if distance <= bundle["eps"]:

                cluster = int(
                    bundle["core_labels"][nearest_index]
                )

            else:

                cluster = -1

            method = "Nearest-core approximate assignment"

    segment = metadata["segment_mapping"].get(
        str(cluster),
        "Unassigned Vehicle"
    )

    return {
        "Cluster": cluster,
        "Market Segment": segment,
        "Algorithm": algorithm,
        "Assignment Method": method
    }


def explain_price(vehicle):

    import shap

    metadata = load_metadata(
        "price_model_metadata.json"
    )

    pipeline = load_model(
        "car_price_predictor.pkl"
    )

    input_df = prepare_vehicle(vehicle)

    input_df = input_df[
        metadata["input_features"]
    ]

    preprocessor = pipeline.named_steps["preprocessor"]

    trained_model = pipeline.steps[-1][1]

    processed = preprocessor.transform(input_df)

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    prediction = float(
        pipeline.predict(input_df)[0]
    )

    with threadpool_limits(limits=1):

        # XGBoost native SHAP contributions
        if hasattr(trained_model, "get_booster"):

            import xgboost as xgb

            booster = trained_model.get_booster()

            matrix = xgb.DMatrix(processed)

            contributions = booster.predict(
                matrix,
                pred_contribs=True
            )

            values = contributions[0, :-1]

            base_value = float(
                contributions[0, -1]
            )

        # Random Forest or Decision Tree
        else:

            dense = (
                processed.toarray()
                if sparse.issparse(processed)
                else np.asarray(processed)
            )

            explainer = shap.TreeExplainer(
                trained_model,
                feature_perturbation="tree_path_dependent"
            )

            explanation = explainer(
                dense,
                check_additivity=False
            )

            values = np.asarray(
                explanation.values
            ).reshape(-1)

            base_value = float(
                np.asarray(
                    explanation.base_values
                ).reshape(-1)[0]
            )

    reconstructed = base_value + values.sum()

    if not np.isclose(
        reconstructed,
        prediction,
        rtol=1e-5,
        atol=0.1
    ):

        raise ValueError(
            "SHAP explanation consistency check failed. "
            "The explanation cannot be displayed safely."
        )

    result = pd.DataFrame({
        "Feature": feature_names,
        "Contribution": values
    })

    result["Feature"] = (
        result["Feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )

    result["Absolute Contribution"] = (
        result["Contribution"].abs()
    )

    result = result.sort_values(
        "Absolute Contribution",
        ascending=False
    )

    return {
        "Prediction": prediction,
        "Base Value": base_value,
        "Contributions": result,
        "Reconstructed Price": float(reconstructed)
    }