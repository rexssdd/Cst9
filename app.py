from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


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
ATTACK_DEMO = {
    "sttl": 36.0,
    "ct_state_ttl": 0.0,
    "dload": 0.0,
    "rate": 4391.768139446517,
    "dmean": 562.0,
    "dttl": 31.0,
    "ackdat": 0.0032016486032941842,
    "sload": 4480523.497832372,
    "sbytes": 1769.0,
    "proto": "tcp",
    "service": "http",
    "state": "FIN",
}
NORMAL_DEMO = {
    "sttl": 31.0,
    "ct_state_ttl": 0.0,
    "dload": 2905838.8427002197,
    "rate": 9050.666632963561,
    "dmean": 152.0,
    "dttl": 26.0,
    "ackdat": 0.0,
    "sload": 13265780.362187982,
    "sbytes": 5429.0,
    "proto": "tcp",
    "service": "-",
    "state": "FIN",
}
LABEL_CANDIDATES = ("label", "target", "class", "attack", "y_true", "is_attack")
METRIC_DESCRIPTIONS = {
    "accuracy": "Correct predictions out of all predictions.",
    "balanced_accuracy": "Average recall across Normal and Attack.",
    "precision": "Attack predictions that were actually attacks.",
    "recall": "Actual attacks that were detected.",
    "specificity": "Actual normal records that were correctly identified.",
    "f1": "Balance between precision and recall.",
    "matthews_correlation": "Correlation between actual and predicted labels.",
    "cohen_kappa": "Agreement adjusted for chance.",
    "roc_auc": "Ability to rank attacks above normal records.",
    "average_precision": "Area under the precision-recall curve.",
    "negative_predictive_value": "Normal predictions that were actually normal.",
    "false_positive_rate": "Normal records incorrectly flagged as attacks.",
    "false_negative_rate": "Attacks missed by the model.",
    "false_discovery_rate": "Attack predictions that were actually normal.",
    "false_omission_rate": "Normal predictions that were actually attacks.",
}


def inject_style():
    st.markdown(
        """
        <style>
        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.035);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 14px;
            padding: 14px;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.86rem;
        }
        .hero {
            padding: 1.1rem 1.25rem;
            border-radius: 18px;
            background: linear-gradient(120deg, rgba(37,99,235,.22), rgba(16,185,129,.12));
            border: 1px solid rgba(255,255,255,.10);
            margin-bottom: 1.25rem;
        }
        .hero h2 {
            margin: 0 0 .25rem 0;
        }
        .hero p {
            margin: 0;
            opacity: .82;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def find_label_column(frame):
    normalized = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in LABEL_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]
    return None


def normalize_binary_labels(values):
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all() and set(numeric.unique()).issubset({0, 1}):
        return numeric.astype(int).to_numpy()

    mapping = {
        "0": 0,
        "normal": 0,
        "benign": 0,
        "legitimate": 0,
        "not_attack": 0,
        "1": 1,
        "attack": 1,
        "anomaly": 1,
        "malicious": 1,
        "intrusion": 1,
    }
    normalized = values.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        invalid = sorted(set(values[normalized.isna()].astype(str)))
        raise ValueError(
            "Ground-truth labels must be 0/1 or Normal/Attack "
            f"(unrecognized values: {', '.join(invalid[:5])})"
        )
    return normalized.astype(int).to_numpy()


def calculate_metrics(y_true, y_pred, scores):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = map(int, (tn, fp, fn, tp))
    specificity = tn / (tn + fp) if tn + fp else 0.0
    negative_predictive_value = tn / (tn + fn) if tn + fn else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    false_negative_rate = fn / (fn + tp) if fn + tp else 0.0
    false_discovery_rate = fp / (fp + tp) if fp + tp else 0.0
    false_omission_rate = fn / (fn + tn) if fn + tn else 0.0

    metrics = {
        "rows": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "matthews_correlation": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "negative_predictive_value": negative_predictive_value,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "false_discovery_rate": false_discovery_rate,
        "false_omission_rate": false_omission_rate,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "normal_support": int((y_true == 0).sum()),
        "attack_support": int((y_true == 1).sum()),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, scores)
        metrics["average_precision"] = average_precision_score(y_true, scores)
    else:
        metrics["roc_auc"] = None
        metrics["average_precision"] = None

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    )
    report_frame = pd.DataFrame(report).T.reset_index(names="class")
    matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Normal", "Actual Attack"],
        columns=["Predicted Normal", "Predicted Attack"],
    )
    return metrics, matrix, report_frame


def metric_value(value):
    if value is None:
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return f"{float(value):.4f}"


def render_metric_grid(metrics, keys):
    columns = st.columns(len(keys))
    for column, key in zip(columns, keys):
        with column:
            st.metric(key.replace("_", " ").title(), metric_value(metrics[key]))


def render_evaluation(result, label_column):
    st.markdown("## Evaluation dashboard")
    try:
        y_true = normalize_binary_labels(result[label_column])
    except Exception as exc:
        st.error(f"Could not evaluate ground truth: {exc}")
        return

    y_pred = (result["prediction"] == "Attack").astype(int).to_numpy()
    scores = result["decision_score"].to_numpy(dtype=float)
    metrics, matrix, report = calculate_metrics(y_true, y_pred, scores)

    st.success(
        f"Ground-truth column `{label_column}` detected. "
        "Metrics are computed against the model's binary predictions."
    )

    render_metric_grid(
        metrics,
        ["accuracy", "balanced_accuracy", "precision", "recall", "f1"],
    )
    render_metric_grid(
        metrics,
        [
            "specificity",
            "negative_predictive_value",
            "matthews_correlation",
            "cohen_kappa",
            "roc_auc",
        ],
    )
    render_metric_grid(
        metrics,
        [
            "average_precision",
            "false_positive_rate",
            "false_negative_rate",
            "false_discovery_rate",
            "false_omission_rate",
        ],
    )

    matrix_column, report_column = st.columns([0.42, 0.58])
    with matrix_column:
        st.markdown("### Confusion matrix")
        st.dataframe(
            matrix.style.format("{:,}"),
            use_container_width=True,
        )
        st.caption(
            "Rows are actual labels; columns are predicted labels. "
            "The attack class is positive."
        )
        count_columns = st.columns(2)
        count_columns[0].metric("True positives", metrics["tp"])
        count_columns[1].metric("True negatives", metrics["tn"])
        count_columns[0].metric("False positives", metrics["fp"])
        count_columns[1].metric("False negatives", metrics["fn"])

    with report_column:
        st.markdown("### Classification report")
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.caption(
            "The report includes per-class precision, recall, F1, support, "
            "macro average, and weighted average."
        )

    with st.expander("Complete metric definitions and values"):
        metric_table = pd.DataFrame(
            [
                {
                    "metric": key,
                    "value": metric_value(value),
                    "description": METRIC_DESCRIPTIONS.get(key, "Evaluation count."),
                }
                for key, value in metrics.items()
            ]
        )
        st.dataframe(metric_table, use_container_width=True, hide_index=True)

    st.download_button(
        "Download evaluation metrics",
        data=pd.Series(metrics).to_json(indent=2).encode("utf-8"),
        file_name="cst9_evaluation_metrics.json",
        mime="application/json",
        use_container_width=True,
    )


def render_manual(model, threshold):
    st.subheader("Manual record")
    st.caption("Enter one network flow record and run the CST9 hybrid classifier.")

    demo_columns = st.columns(2)
    run_demo = None
    with demo_columns[0]:
        if st.button(
            "Run Attack demo",
            type="secondary",
            use_container_width=True,
            key="manual_attack_demo",
        ):
            run_demo = ATTACK_DEMO
    with demo_columns[1]:
        if st.button(
            "Run Normal demo",
            type="secondary",
            use_container_width=True,
            key="manual_normal_demo",
        ):
            run_demo = NORMAL_DEMO

    if run_demo is not None:
        for feature, value in run_demo.items():
            st.session_state[f"manual_{feature}"] = value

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

    predict_record = st.button(
        "Predict record",
        type="primary",
        use_container_width=True,
        key="manual_predict",
    )
    if predict_record or run_demo is not None:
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
    st.subheader("Batch evaluation")
    st.caption(
        "Upload a CSV with the required flow features. Include a `label` column "
        "(0/1 or Normal/Attack) to automatically calculate evaluation metrics."
    )
    uploaded = st.file_uploader(
        "Choose a CSV dataset",
        type=["csv"],
        key="batch_csv",
        help="Required: nine numeric features plus proto, service, and state.",
    )
    if uploaded is None:
        st.info("Upload a CSV to run predictions and evaluation.")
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

    label_column = find_label_column(frame)
    attack_count = int((result["prediction"] == "Attack").sum())
    normal_count = int((result["prediction"] == "Normal").sum())

    st.markdown("## Prediction summary")
    summary_columns = st.columns(3)
    summary_columns[0].metric("Rows", f"{len(result):,}")
    summary_columns[1].metric("Predicted attacks", f"{attack_count:,}")
    summary_columns[2].metric("Predicted normal", f"{normal_count:,}")

    if label_column is None:
        st.info(
            "No ground-truth label column was found. Add `label`, `target`, "
            "`class`, `attack`, `y_true`, or `is_attack` to calculate metrics."
        )
    else:
        render_evaluation(result, label_column)

    st.markdown("## Prediction results")
    with st.expander("Preview uploaded data", expanded=False):
        st.dataframe(frame.head(10), use_container_width=True)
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
    inject_style()
    st.markdown(
        """
        <div class="hero">
          <h2>CST9 Hybrid Intrusion Detection</h2>
          <p>Isolation Forest feature augmentation + RBF SVM network-flow classifier</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        artifact, model, threshold = load_model()
    except Exception as exc:
        st.error(f"Model load failed: {exc}")
        st.stop()

    st.sidebar.header("Model status")
    st.sidebar.success("CST9 E5 loaded")
    st.sidebar.metric("Decision threshold", f"{threshold:.6f}")
    st.sidebar.caption("The model was trained on UNSW-NB15 official partitions.")

    manual_tab, batch_tab, info_tab = st.tabs(
        ["Manual prediction", "Batch evaluation", "Model info"]
    )
    with manual_tab:
        render_manual(model, threshold)
    with batch_tab:
        render_batch(model, threshold)
    with info_tab:
        render_model_info(artifact, model, threshold)


if __name__ == "__main__":
    main()
