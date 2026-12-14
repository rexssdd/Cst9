from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


RAW_PATH = Path(r"C:\Users\rexce\Downloads\DataSets\UNSW-NB15_1.csv")
OUTPUT_PATH = Path(__file__).with_name("UNSW-NB15_1_cst9_compat.csv")
MODEL_PATH = Path(__file__).with_name("cst9_cpu_model.joblib")
MAX_ROWS = 100_000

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
APP_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_raw_partition():
    raw = pd.read_csv(RAW_PATH, header=None, nrows=MAX_ROWS)
    if raw.shape[1] != 49:
        raise ValueError(f"Expected 49 raw columns, found {raw.shape[1]}")

    duration = pd.to_numeric(raw.iloc[:, 6], errors="coerce")
    packet_count = pd.to_numeric(raw.iloc[:, 16], errors="coerce") + pd.to_numeric(
        raw.iloc[:, 17], errors="coerce"
    ) - 1
    rate = np.divide(
        packet_count.to_numpy(dtype=float),
        duration.to_numpy(dtype=float),
        out=np.zeros(len(raw), dtype=float),
        where=duration.to_numpy(dtype=float) > 0,
    )

    compatible = pd.DataFrame(
        {
            "sttl": raw.iloc[:, 9],
            "ct_state_ttl": raw.iloc[:, 36],
            "dload": raw.iloc[:, 15],
            "rate": rate,
            "dmean": raw.iloc[:, 23],
            "dttl": raw.iloc[:, 10],
            "ackdat": raw.iloc[:, 34],
            "sload": raw.iloc[:, 14],
            "sbytes": raw.iloc[:, 7],
            "proto": raw.iloc[:, 4],
            "service": raw.iloc[:, 13],
            "state": raw.iloc[:, 5],
            "label": raw.iloc[:, 48],
        }
    )
    compatible[APP_COLUMNS] = compatible[APP_COLUMNS].replace([np.inf, -np.inf], np.nan)
    compatible[CATEGORICAL_FEATURES] = compatible[CATEGORICAL_FEATURES].fillna(
        "__MISSING__"
    ).astype(str)
    compatible = compatible.dropna(subset=NUMERIC_FEATURES)
    compatible.to_csv(OUTPUT_PATH, index=False)
    return compatible


def evaluate(compatible):
    artifact = joblib.load(MODEL_PATH)
    model = artifact["models"]["E5"]
    threshold = float(artifact["thresholds"]["E5"])
    scores = model.decision_function(compatible[APP_COLUMNS].to_numpy(dtype=object))
    predictions = (scores >= threshold).astype(int)
    labels = compatible["label"].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    metrics = {
        "rows": len(labels),
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": threshold,
    }
    output = compatible.copy()
    output["decision_score"] = scores
    output["prediction"] = predictions
    output.to_csv(OUTPUT_PATH, index=False)
    return metrics


def main():
    compatible = prepare_raw_partition()
    metrics = evaluate(compatible)
    print(f"Compatibility CSV: {OUTPUT_PATH}")
    print(metrics)


if __name__ == "__main__":
    main()
