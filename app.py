from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("cst9_cpu_model.joblib")
NUMERIC_FEATURES = [
    "sttl",
    "ct_state_ttl",
    "dload",
    "rate",
    "dmean",
    "dttl",
    "ackdat",
    "sload",
    "sbytes",
]
CATEGORICAL_FEATURES = ["proto", "service", "state"]
REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
DEFAULT_VALUES = {
    "sttl": 252.0,
    "ct_state_ttl": 0.0,
    "dload": 8495.365234,
    "rate": 74.08749,
    "dmean": 43.0,
    "dttl": 254.0,
    "ackdat": 0.0,
    "sload": 14158.94238,
    "sbytes": 258.0,
}
DEFAULT_CATEGORIES = {"proto": "tcp", "service": "-", "state": "FIN"}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)
    model = artifact["models"]["E5"]
    threshold = float(artifact["thresholds"]["E5"])
    return artifact, model, threshold


def predict_frame(frame, model, threshold):
    frame = frame.copy()
    numeric = frame[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Invalid or missing numeric values in: {', '.join(bad)}")
    frame[NUMERIC_FEATURES] = numeric
    frame[CATEGORICAL_FEATURES] = frame[CATEGORICAL_FEATURES].fillna("__MISSING__").astype(str)
    scores = np.asarray(model.decision_function(frame[REQUIRED_COLUMNS].to_numpy(dtype=object))).ravel()
    predictions = (scores >= threshold).astype(int)
    output = frame.copy()
    output["decision_score"] = scores
    output["prediction"] = np.where(predictions == 1, "Attack", "Normal")
    output["threshold"] = threshold
    return output


def category_options(model, column):
    encoder = model.feature_map.encoder_
    column_index = CATEGORICAL_FEATURES.index(column)
    values = encoder.categories_[column_index].tolist()
    return sorted(values, key=str)


def render_manual(model, threshold):
    st.subheader("Manual record")
    st.caption("Enter one network flow record and run the CST9 hybrid classifier.")

    numeric_columns = st.columns(3)
    numeric_inputs = {}
    for index, feature in enumerate(NUMERIC_FEATURES):
        with numeric_columns[index % 3]:
            numeric_inputs[feature] = st.number_input(
                feature,
                value=float(DEFAULT_VALUES[feature]),
                format="%.6f",
                key=f"manual_{feature}",
            )

    category_columns = st.columns(3)
    category_inputs = {}
    for index, feature in enumerate(CATEGORICAL_FEATURES):
        options = category_options(model, feature)
        default = DEFAULT_CATEGORIES[feature]
        default_index = options.index(default) if default in options else 0
        with category_columns[index]:
            category_inputs[feature] = st.selectbox(
                feature,
                options=options,
                index=default_index,
                key=f"manual_{feature}",
            )

    if st.button("Predict record", type="primary", use_container_width=True):
        record = pd.DataFrame([{**numeric_inputs, **category_inputs}])
        try:
            result = predict_frame(record, model, threshold)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return
        score = float(result.loc[0, "decision_score"])
        prediction = result.loc[0, "prediction"]
        if prediction == "Attack":
            st.error("Prediction: **Attack**")
        else:
            st.success("Prediction: **Normal**")
        metric_columns = st.columns(3)
        metric_columns[0].metric("Decision score", f"{score:.6f}")
        metric_columns[1].metric("Threshold", f"{threshold:.6f}")
        metric_columns[2].metric("Margin", f"{score - threshold:+.6f}")
        st.caption("Positive margin means the score crossed the model's attack threshold.")


def render_batch(model, threshold):
    st.subheader("Batch CSV prediction")
    st.caption(
        "Upload a CSV containing the nine numerical fields and proto, service, and state."
    )
    uploaded = st.file_uploader("Choose CSV", type=["csv"], key="batch_csv")
    if uploaded is None:
        return

    try:
        frame = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        return

    try:
        result = predict_frame(frame, model, threshold)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    attack_count = int((result["prediction"] == "Attack").sum())
    normal_count = int((result["prediction"] == "Normal").sum())
    metric_columns = st.columns(3)
    metric_columns[0].metric("Rows", len(result))
    metric_columns[1].metric("Attacks", attack_count)
    metric_columns[2].metric("Normal", normal_count)
    st.dataframe(result, use_container_width=True)
    st.download_button(
        "Download predictions",
        data=result.to_csv(index=False).encode("utf-8"),
        file_name="cst9_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_model_info(artifact, model, threshold):
    st.subheader("Model information")
    metadata = artifact.get("metadata", {})
    parameters = metadata.get("parameters", {})
    st.json(
        {
            "model": "CST9 E5 CPU-compatible hybrid",
            "features": artifact.get("features", []),
            "categorical_features": CATEGORICAL_FEATURES,
            "threshold": threshold,
            "parameters": parameters,
            "training_rows": metadata.get("training_rows"),
            "validation_group_mcc": metadata.get("validation_group_mcc"),
        }
    )
    st.caption(
        "The app uses a CPU-compatible CST9 E5 artifact trained from the official "
        "UNSW-NB15 partitions with the notebook's selected hyperparameters."
    )


def main():
    st.set_page_config(page_title="CST9 Hybrid IDS", page_icon="shield", layout="wide")
    st.title("CST9 Hybrid Intrusion Detection")
    st.caption("Isolation Forest + RBF SVM network-flow classifier")

    try:
        artifact, model, threshold = load_model()
    except Exception as exc:
        st.error(f"Model load failed: {exc}")
        st.stop()

    st.sidebar.header("Model status")
    st.sidebar.success("CST9 E5 loaded")
    st.sidebar.metric("Decision threshold", f"{threshold:.6f}")
    st.sidebar.caption("The model was trained on UNSW-NB15 official partitions.")

    manual_tab, batch_tab, info_tab = st.tabs(["Manual prediction", "Batch CSV", "Model info"])
    with manual_tab:
        render_manual(model, threshold)
    with batch_tab:
        render_batch(model, threshold)
    with info_tab:
        render_model_info(artifact, model, threshold)


if __name__ == "__main__":
    main()
