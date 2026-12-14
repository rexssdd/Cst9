from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cst9_model_components import FeatureMap, HybridPredictor


SEED = 42
FEATURES = ["sttl", "ct_state_ttl", "dload", "rate", "dmean", "dttl", "ackdat", "sload", "sbytes"]
CATEGORICAL = ["proto", "service", "state"]
DISCRETE = [0, 1, 5]
CONTINUOUS = [i for i in range(9) if i not in DISCRETE]
TRAIN_SIZE = 20_000
PARAMS = {
    "C": 14.58777166710981,
    "gamma": 0.25611671893799737,
    "preprocessing": "log_standard",
    "weight": 0.375,
    "ratio": 0.75,
    "neighbors": 3,
}


def read_partition(path):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    frame = frame[FEATURES + CATEGORICAL + ["label"]]
    frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    frame[CATEGORICAL] = frame[CATEGORICAL].fillna("__MISSING__").astype(str)
    return frame


def choose_holdout(y, groups, seed):
    candidates = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y, groups
        )
    )
    eligible = [
        (fit, test)
        for fit, test in candidates
        if len(np.unique(y[fit])) == 2 and len(np.unique(y[test])) == 2
    ]
    return min(
        eligible,
        key=lambda split: abs(len(split[1]) / len(y) - 1 / 5)
        + abs(y[split[1]].mean() - y.mean()),
    )


def group_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse]


def group_threshold(y, scores, groups):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    weights = group_weights(groups)
    order = np.argsort(-scores, kind="stable")
    y, scores, weights = y[order], scores[order], weights[order]
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    tp = np.r_[0.0, np.cumsum(weights * y)[ends]]
    fp = np.r_[0.0, np.cumsum(weights * (1 - y))[ends]]
    fn = np.maximum(0.0, np.sum(weights * y) - tp)
    tn = np.maximum(0.0, np.sum(weights * (1 - y)) - fp)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    values = np.divide(
        tp * tn - fp * fn,
        denominator,
        out=np.zeros_like(tp),
        where=denominator > 0,
    )
    cuts = np.r_[np.nextafter(scores[0], np.inf), scores[ends]]
    choices = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))
    best = choices[np.argmin(abs(cuts[choices]))]
    return float(cuts[best]), float(values[best])


def resample_raw(X, y):
    sizes = np.bincount(y, minlength=2)
    minority = int(sizes.min())
    majority = int(sizes.max())
    target = minority + max(1, int(np.ceil(PARAMS["ratio"] * (majority - minority))))
    numeric = np.asarray(X[:, :9], dtype=float)
    scaler = StandardScaler().fit(numeric[:, CONTINUOUS])
    scaled = numeric.copy()
    scaled[:, CONTINUOUS] = scaler.transform(numeric[:, CONTINUOUS])
    codes = []
    codebooks = []
    for column in range(9, X.shape[1]):
        values, encoded = np.unique(np.asarray(X[:, column], dtype=str), return_inverse=True)
        codebooks.append(values)
        codes.append(encoded)
    scaled = np.column_stack([scaled] + codes)
    categorical = DISCRETE + list(range(9, scaled.shape[1]))
    sampler = SMOTENC(
        categorical_features=categorical,
        sampling_strategy={int(np.argmin(sizes)): target},
        k_neighbors=min(PARAMS["neighbors"], minority - 1),
        random_state=SEED,
    )
    sampled, labels = sampler.fit_resample(scaled, y)
    synthetic = np.asarray(sampled[len(X):], dtype=float)
    synthetic[:, CONTINUOUS] = scaler.inverse_transform(synthetic[:, CONTINUOUS])
    decoded = np.empty((len(synthetic), X.shape[1]), dtype=object)
    decoded[:, :9] = synthetic[:, :9]
    for column, values in enumerate(codebooks, 9):
        indices = synthetic[:, column].astype(int)
        decoded[:, column] = values[indices]
    return np.vstack([X, decoded]), np.asarray(labels, dtype=int)


def main():
    train_path = Path(r"C:\Users\rexce\Downloads\DataSets\UNSW_NB15_training-set.csv")
    test_path = Path(r"C:\Users\rexce\Downloads\DataSets\UNSW_NB15_testing-set.csv")
    train = read_partition(train_path)
    test = read_partition(test_path)
    combined = pd.concat([train, test], ignore_index=True)
    y = combined["label"].to_numpy(dtype=int)
    X = combined[FEATURES + CATEGORICAL]
    valid = ~X.isna().any(axis=1).to_numpy()
    X = X.loc[valid].copy()
    X = X.mask(X == 0, 0.0).reset_index(drop=True)
    y = y[valid]
    groups = pd.util.hash_pandas_object(X[FEATURES], index=False).to_numpy()

    train_idx, test_idx = choose_holdout(y, groups, SEED)
    fit_rel, val_rel = choose_holdout(y[train_idx], groups[train_idx], SEED + 1)
    fit_idx, val_idx = train_idx[fit_rel], train_idx[val_rel]

    X_fit = X.iloc[fit_idx].reset_index(drop=True)
    y_fit = y[fit_idx]
    groups_fit = groups[fit_idx]
    X_val = X.iloc[val_idx].reset_index(drop=True)
    y_val = y[val_idx]
    groups_val = groups[val_idx]

    fit_subset, _, y_subset, _ = train_test_split(
        np.arange(len(X_fit)),
        y_fit,
        train_size=TRAIN_SIZE,
        stratify=y_fit,
        random_state=SEED,
    )
    X_fit = X_fit.iloc[fit_subset].reset_index(drop=True)
    y_fit = y_subset
    groups_fit = groups_fit[fit_subset]

    dedupe = ~pd.DataFrame({"group": groups_fit, "label": y_fit}).duplicated().to_numpy()
    X_fit = X_fit.iloc[dedupe].reset_index(drop=True)
    y_fit = y_fit[dedupe]
    groups_fit = groups_fit[dedupe]

    feature_map = FeatureMap(
        augmented=True,
        preprocessing=PARAMS["preprocessing"],
        weight=PARAMS["weight"],
        seed=SEED,
    ).fit(X_fit.to_numpy(dtype=object))
    resampled_X, resampled_y = resample_raw(X_fit.to_numpy(dtype=object), y_fit)
    transformed = feature_map.transform(resampled_X)
    svc = SVC(
        C=PARAMS["C"],
        gamma=PARAMS["gamma"],
        kernel="rbf",
        cache_size=512,
    ).fit(transformed, resampled_y)
    model = HybridPredictor(feature_map, svc)

    validation_scores = model.decision_function(X_val.to_numpy(dtype=object))
    threshold, validation_mcc = group_threshold(y_val, validation_scores, groups_val)
    artifact = {
        "metadata": {
            "backend": "cpu",
            "seed": SEED,
            "training_rows": len(resampled_X),
            "validation_group_mcc": validation_mcc,
            "parameters": PARAMS,
            "source": "UNSW-NB15 official partitions",
        },
        "features": FEATURES,
        "models": {"E5": model},
        "thresholds": {"E5": threshold},
    }
    output = Path(__file__).with_name("cst9_cpu_model.joblib")
    joblib.dump(artifact, output, compress=3)
    print(f"Saved {output} | threshold={threshold:.8f} | MCC={validation_mcc:.8f}")


if __name__ == "__main__":
    main()
