# CST9 Hybrid Intrusion Detection Streamlit App

This app runs the CPU-compatible CST9 E5 hybrid model from the notebook:
Isolation Forest feature augmentation plus an RBF SVM classifier.

## Run

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app accepts a single flow record or a CSV containing:

- `sttl`, `ct_state_ttl`, `dload`, `rate`, `dmean`, `dttl`, `ackdat`, `sload`, `sbytes`
- `proto`, `service`, `state`

The Manual prediction tab includes **Run Attack demo** and **Run Normal demo**
buttons. Each button loads a representative flow and predicts it in one click.

The bundled `cst9_cpu_model.joblib` is generated from the official UNSW-NB15
partitions using the notebook's selected E5 parameters.

## Generated independent test dataset

The repository includes `generated_cst9_test.csv`, a 20,000-row synthetic
dataset with the exact CST9 feature schema. It is generated from class-specific
UNSW-NB15 distributions with numeric perturbation, and it contains no exact
source-row overlap.

Regenerate it with:

```powershell
python generate_synthetic_dataset.py --rows-per-class 10000
```

The script writes `generated_cst9_metrics.json` with the model's evaluation
metrics and generation provenance. This dataset is a synthetic proof/test
dataset, not a real-world external benchmark.
