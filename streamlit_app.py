"""CS-AKI risk calculator — research prototype (fixed 18 variables, SVM-RBF).

Run locally:  streamlit run streamlit_app.py

The selected family and feature list are read from ``model_card.json`` and
``feature_metadata.csv``; this file contains no hard-coded model coefficients
or feature names.  All scoring goes through ``scoring.py`` (``logit(p)`` for
probability-emitting models, ``decision_function`` for SVM-RBF, then Platt
calibration).  Only the single selected model is bundled.

Not a medical device.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent
APP = ROOT
ART = APP / "artifacts"


def _load_scoring():
    spec = importlib.util.spec_from_file_location(
        "scoring", APP / "scoring.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SCORING = _load_scoring()

SHAP_UNIT = {
    "lr": "log-odds",
    "rf": "log-odds", "xgb": "log-odds", "lgbm": "log-odds",
    "catboost": "log-odds",
    "svm": "decision score",
    "mlp": "predicted probability",
}

st.set_page_config(page_title="CS-AKI Risk Calculator (research prototype)",
                   page_icon="🫀", layout="wide")


def _bundle_signature() -> str:
    """Hash of the bundled data files; invalidates the resource cache when they change."""
    files = [APP / "model_card.json", APP / "feature_metadata.csv",
             ART / "model.joblib", ART / "imputer.joblib",
             ART / "scaler.joblib", ART / "background.joblib",
             APP / "examples.json"]
    h = hashlib.sha1()
    for f in files:
        if f.is_file():
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


@st.cache_resource
def load_bundle(signature: str):
    card = json.loads((APP / "model_card.json").read_text(encoding="utf-8"))
    meta = pd.read_csv(APP / "feature_metadata.csv", encoding="utf-8-sig")
    art = joblib.load(ART / "model.joblib")
    imp = joblib.load(ART / "imputer.joblib")
    scaler = None
    if (ART / "scaler.joblib").is_file():
        scaler = joblib.load(ART / "scaler.joblib")
    background = joblib.load(ART / "background.joblib")
    examples = json.loads((APP / "examples.json").read_text(encoding="utf-8"))
    return meta, imp, scaler, art, background, examples, card


def build_explainer(algo: str, model, background):
    if algo == "lr":
        return shap.LinearExplainer(model, background)
    if algo in ("rf", "xgb", "lgbm", "catboost"):
        return shap.TreeExplainer(model)
    if algo == "svm":
        return shap.PermutationExplainer(
            lambda M: model.decision_function(M), background, seed=42)
    return shap.PermutationExplainer(
        lambda M: model.predict_proba(M)[:, 1], background, seed=42)


meta, imp, scaler, art, background, examples, card = load_bundle(_bundle_signature())
MODEL = art["model"]
CALIBRATOR = art["calibrator"]
ALGO = card["selected_model"]
if art["algo"] != ALGO:
    raise RuntimeError("model artifact does not match the model card")
FEATURES = art["features"]
if len(FEATURES) != card["n_features"]:
    raise RuntimeError("artifact feature count does not match the model card")
EXPLAINER = build_explainer(ALGO, MODEL, background)
META = meta.set_index("feature")
CORE = meta.loc[meta["group"] == "Core", "feature"].tolist()
if len(CORE) < 3:
    CORE = FEATURES[: min(12, len(FEATURES))]
CORE_SET = set(CORE)
GROUPS = [g for g in meta["group"].drop_duplicates().tolist() if g != "Core"]


def coerce(f: str, v) -> float | bool:
    row = META.loc[f]
    d = float(row["default"])
    if not np.isfinite(d):
        d = 0.0
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        v = d
    v = float(v)
    return bool(v >= 0.5) if row["kind"] == "binary" else v


def ensure_state() -> None:
    for f in FEATURES:
        key = f"f_{f}"
        if key not in st.session_state:
            st.session_state[key] = coerce(f, None)


def load_example(name: str) -> None:
    prof = examples[name]
    for f in FEATURES:
        st.session_state[f"f_{f}"] = coerce(f, prof.get(f))


def widget(f: str) -> None:
    row = META.loc[f]
    key = f"f_{f}"
    label = str(row["label"])
    if row["kind"] == "binary":
        st.checkbox(label, key=key, help=f"Feature: {f}")
        return
    lo, hi = float(row["vmin"]), float(row["vmax"])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        lo, hi = -1e6, 1e6
    step = max((hi - lo) / 1000.0, 1e-4)
    st.number_input(label, min_value=lo, max_value=hi,
                    step=step, key=key,
                    help=f"Feature: {f}; 5–95% range "
                         f"{row['q05']:.3g}–{row['q95']:.3g}")


def risk_band(p: float) -> tuple[str, str]:
    pct = card["prediction_percentiles"]
    if p < pct["50"]:
        return "Low (relative)", "🟢"
    if p < pct["75"]:
        return "Moderate (relative)", "🟡"
    if p < pct["90"]:
        return "High (relative)", "🟠"
    return "Very high (relative)", "🔴"


def predict(values: pd.DataFrame) -> tuple[float, np.ndarray]:
    p, Z = SCORING.predict(imp, scaler, MODEL, CALIBRATOR, FEATURES, values)
    return float(p[0]), Z


def shap_values(Z: np.ndarray) -> np.ndarray:
    if ALGO in ("svm", "mlp"):
        expl = EXPLAINER(Z, max_evals=2 * len(FEATURES) + 1)
        sv = np.asarray(expl.values)
    else:
        sv = EXPLAINER.shap_values(Z)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
    return sv.reshape(-1)[: len(FEATURES)]


st.title("🫀 Cardiac Surgery-Associated Acute Kidney Injury (CS-AKI) Risk Calculator")
st.caption(f"Research prototype · Selected model: {card['model']} · Not a medical device")

with st.sidebar:
    st.header("How to use")
    st.markdown(
        "- Inputs are the worst or mean value in the **first 24 h after ICU admission**.\n"
        "- Outcome: **full KDIGO AKI within 7 days of ICU admission**; the creatinine "
        "reference is the **first hospital-admission creatinine** (first ICU creatinine "
        "if none).\n"
        "- Unmeasured items keep their default value (the MIMIC-IV median).\n"
        "- Probabilities are for research only and **do not replace clinical judgement**.\n"
        "- The model was developed in MIMIC-IV; external calibration, landmark and "
        "fairness results are in the **Model information** tab.")
    st.divider()
    ex = st.selectbox("Load an example patient", ["median", "high_risk", "low_risk"],
                      format_func=lambda x: {"median": "Median patient",
                                             "high_risk": "High-risk example",
                                             "low_risk": "Low-risk example"}[x])
    if st.button("Apply example", use_container_width=True):
        load_example(ex)
        st.rerun()
    st.divider()
    st.metric("Nested CV AUC", f"{card['nested_cv_auc']:.3f}")
    st.caption(f"95% CI {card['nested_cv_auc_ci'][0]:.3f}–"
               f"{card['nested_cv_auc_ci'][1]:.3f} · "
               f"Brier {card['brier']:.3f}")

ensure_state()

tab_core, tab_all, tab_about = st.tabs(["Quick assessment (core variables)", "All inputs", "Model information"])

with tab_core:
    st.subheader("Core clinical variables")
    cols = st.columns(3)
    for i, f in enumerate(CORE):
        with cols[i % 3]:
            widget(f)

with tab_all:
    st.subheader("All model inputs (unchanged items keep their defaults)")
    for g in GROUPS:
        feats = [f for f in meta.loc[meta["group"] == g, "feature"].tolist()
                 if f not in CORE_SET]
        if not feats:
            continue
        with st.expander(f"{g} ({len(feats)} items)", expanded=False):
            cols = st.columns(3)
            for i, f in enumerate(feats):
                with cols[i % 3]:
                    widget(f)

values = pd.DataFrame([[st.session_state[f"f_{f}"] for f in FEATURES]],
                      columns=FEATURES)
p, Z = predict(values)

st.divider()
left, right = st.columns([1, 2])
with left:
    st.metric("Predicted probability of 7-day full KDIGO AKI", f"{100 * p:.1f}%")
    band, emoji = risk_band(p)
    st.markdown(f"### {emoji} Relative risk band: {band}")
    st.caption(f"Band based on the development-cohort prediction distribution: "
               f"P50={card['prediction_percentiles']['50']:.3f}, "
               f"P75={card['prediction_percentiles']['75']:.3f}, "
               f"P90={card['prediction_percentiles']['90']:.3f}")
with right:
    sv = shap_values(Z)
    unit = SHAP_UNIT.get(ALGO, "model score")
    contrib = pd.DataFrame({
        "Variable": [META.loc[f, "label"] for f in FEATURES],
        "Input value": values.iloc[0].values,
        f"SHAP ({unit})": sv,
    })
    contrib["Absolute contribution"] = contrib[f"SHAP ({unit})"].abs()
    top = contrib.sort_values("Absolute contribution", ascending=False).head(12).drop(
        columns="Absolute contribution")
    st.subheader("Main contributors to this prediction (SHAP)")
    st.dataframe(top, use_container_width=True, hide_index=True)
    if ALGO in ("svm", "mlp"):
        st.caption("SHAP values for SVM/MLP are approximate (PermutationExplainer) and "
                   "explain the model's raw output (decision score or probability).")

with tab_about:
    st.subheader("Model card")
    st.write(f"**Selected model**: {card['model']}")
    st.write(f"**Eligible models**: {', '.join(card['eligible_models'])}")
    st.write(f"**Excluded by calibration gate**: {', '.join(card['excluded_models']) or 'None'}")
    st.write(f"**Outcome definition**: {card['outcome_definition']}")
    st.write(f"**Development data**: {card['trained_on']}")
    st.write(f"**Nested CV AUC**: {card['nested_cv_auc']:.4f} "
             f" ({card['nested_cv_auc_ci'][0]:.4f}–{card['nested_cv_auc_ci'][1]:.4f})")
    st.write(f"**AUPRC**: {card['auprc']:.4f}; **Brier**: {card['brier']:.4f}; "
             f"**Calibration slope**: {card['calibration_slope']:.3f}; "
             f"**CITL**: {card['citl']:+.3f}")
    ext = card["external_validation"]
    st.write(f"**External validation (frozen)**: eICU AUC {ext['eicu']['auc']:.3f}"
             f" ({ext['eicu']['auc_ci'][0]:.3f}–{ext['eicu']['auc_ci'][1]:.3f}); "
             f"MIMIC-III CareVue AUC "
             f"{ext['mimiciii_overlap_free']['auc']:.3f}"
             f" ({ext['mimiciii_overlap_free']['auc_ci'][0]:.3f}–"
             f"{ext['mimiciii_overlap_free']['auc_ci'][1]:.3f})")
    st.write(f"**Selection rule**: {card['selection_rule']} (result: {card['selection_reason']})")
    st.write(f"**Optuna**: {card['optuna']['n_studies']} studies × "
             f"{card['optuna']['n_trials_per_study']} trials per study; "
             f"TPE seed {card['optuna']['seed']}; "
             f"{card['optuna']['pruner']}")
    st.write(f"**Deployment drift**: max |Δp| = {card['deploy_drift_max_abs']:.2e}; "
             f"seven-algorithm parity max |Δp| = "
             f"{card['deploy_parity_all7_max_abs']:.2e}")
    st.warning("\n".join(f"- {w}" for w in card["warnings"]))
    st.info("This page does not collect or upload any input data; all calculations are performed within this application process.")
