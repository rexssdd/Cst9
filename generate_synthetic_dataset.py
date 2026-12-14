import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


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
INTEGER_FEATURES = ["sttl", "ct_state_ttl", "dmean", "dttl", "sbytes"]
DEFAULT_TRAIN = Path(r"C:\Users\rexce\Downloads\DataSets\UNSW_NB15_training-set.csv")
DEFAULT_TEST = Path(r"C:\Users\rexce\Downloads\DataSets\UNSW_NB15_testing-set.csv")
MODEL_PATH = Path(__file__).with_name("cst9_cpu_model.joblib")
OUTPUT_PATH = Path(__file__).with_name("generated_cst9_test.csv")
METRICS_PATH = Path(__file__).with_name("generated_cst9_metrics.json")


def read_source(path):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    missing = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["label"]) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["label"]].copy()
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )
    frame[CATEGORICAL_FEATURES] = frame[CATEGORICAL_FEATURES].fillna("__MISSING__").astype(str)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["label"]
    )
    frame["label"] = frame["label"].astype(int)
    return frame


def perturb_numeric(base, rng, feature):
    values = base.to_numpy(dtype=float)
    if feature in INTEGER_FEATURES:
        scale = np.maximum(np.std(values), 1.0)
        noise = rng.normal(0.0, scale * 0.04, size=len(values))
        values = np.rint(values + noise)
    else:
        scale = np.maximum(np.std(values), np.abs(values) * 0.05)
        values = values + rng.normal(0.0, scale * 0.04, size=len(values))
    return np.maximum(values, 0.0)


def generate_rows(source, rows_per_class, seed):
    rng = np.random.default_rng(seed)
    generated = []
    for label in (0, 1):
        source_class = source[source["label"] == label]
        if source_class.empty:
            raise ValueError(f"No source rows found for label {label}")
        sampled = source_class.iloc[
            rng.integers(0, len(source_class), size=rows_per_class)
        ].reset_index(drop=True)
        frame = sampled[REQUIRED_COLUMNS].copy()
        for feature in NUMERIC_FEATURES:
            frame[feature] = perturb_numeric(sampled[feature], rng, feature)
        frame["label"] = label
        generated.append(frame)

    result = pd.concat(generated, ignore_index=True)
    result = result.iloc[rng.permutation(len(result))].reset_index(drop=True)
    result = result.drop_duplicates(subset=REQUIRED_COLUMNS)
    if len(result) < 2 * rows_per_class:
        raise RuntimeError("Synthetic generation produced duplicate rows")
    return result


def evaluate(frame):
    artifact = joblib.load(MODEL_PATH)
    model = artifact["models"]["E5"]
    threshold = float(artifact["thresholds"]["E5"])
    scores = model.decision_function(frame[REQUIRED_COLUMNS].to_numpy(dtype=object))
    predictions = (scores >= threshold).astype(int)
    labels = frame["label"].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "rows": len(frame),
        "normal_rows": int((labels == 0).sum()),
        "attack_rows": int((labels == 1).sum()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": threshold,
    }, scores, predictions


def count_source_overlap(source, generated):
    source_hashes = set(
        pd.util.hash_pandas_object(source[REQUIRED_COLUMNS], index=False).to_numpy()
    )
    generated_hashes = pd.util.hash_pandas_object(
        generated[REQUIRED_COLUMNS], index=False
    ).to_numpy()
    return int(sum(value in source_hashes for value in generated_hashes))


def main():
    parser = argparse.ArgumentParser(
        description="Generate and test an independent synthetic CST9 dataset."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--rows-per-class", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    source = pd.concat([read_source(args.train), read_source(args.test)], ignore_index=True)
    generated = generate_rows(source, args.rows_per_class, args.seed)
    metrics, scores, predictions = evaluate(generated)
    metrics.update(
        {
            "dataset_type": "synthetic-generated",
            "generation_method": "class-conditioned bootstrap plus numeric perturbation",
            "seed": args.seed,
            "source_files": [str(args.train), str(args.test)],
            "exact_source_overlap_rows": count_source_overlap(source, generated),
        }
    )

    output = generated.copy()
    output["decision_score"] = scores
    output["prediction"] = predictions
    output.to_csv(OUTPUT_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Generated dataset: {OUTPUT_PATH}")
    print(f"Metrics: {METRICS_PATH}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
