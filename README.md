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

The bundled `cst9_cpu_model.joblib` is generated from the official UNSW-NB15
partitions using the notebook's selected E5 parameters.
