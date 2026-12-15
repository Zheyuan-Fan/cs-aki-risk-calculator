# CS-AKI Risk Calculator — SVM-RBF, 18 variables

A Streamlit web calculator for the research prototype presented in the manuscript
"Seven machine-learning algorithms on a fixed 18-variable set with nested
cross-validation and Bayesian hyperparameter optimisation for cardiac
surgery-associated acute kidney injury: external validation in two databases and
a single deployed model".

## What it does

- Inputs: the 18 fixed variables measured during the first 24 h after ICU
  admission in patients who had open cardiac surgery.
- Output: calibrated 7-day probability of full KDIGO AKI, a relative risk band
  (derived from the development-cohort prediction distribution) and the main
  SHAP contributors for the current case.
- Model: the single pre-registered selected model, SVM-RBF, refitted on the
  full MIMIC-IV development cohort (n = 7,971) with the fixed 18-variable set.

## Performance (frozen model)

| Metric | Value |
|---|---|
| Pooled OOF AUC (MIMIC-IV) | 0.753 (95% CI 0.741–0.765) |
| AUPRC / Brier | 0.915 / 0.145 |
| eICU external AUC | 0.655 (0.640–0.670) |
| MIMIC-III CareVue overlap-free AUC | 0.731 (0.711–0.750) |

## Files

```
streamlit_app.py     Streamlit UI
scoring.py           shared scoring path (imputer -> scaler -> SVM -> Platt)
model_card.json      model card and metadata
feature_metadata.csv feature labels, ranges and defaults
examples.json        example patients (median / high risk / low risk)
artifacts/           model.joblib, imputer.joblib, scaler.joblib, background.joblib
requirements.txt     pinned dependencies
.streamlit/config.toml
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Push this directory to a public GitHub repository.
2. On <https://share.streamlit.io/> choose **Create app** -> this repository ->
   branch `main` -> Main file path `streamlit_app.py` -> Python 3.12 -> Deploy.

## Disclaimer

Research prototype only; not a medical device. The calculator does not replace
clinical judgement and has not been evaluated prospectively.
