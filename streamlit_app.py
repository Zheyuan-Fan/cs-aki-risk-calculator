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

st.set_page_config(page_title="CS-AKI 风险计算器（研究原型）",
                   page_icon="🫀", layout="wide")


@st.cache_resource
def load_bundle():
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


meta, imp, scaler, art, background, examples, card = load_bundle()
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
CORE = meta.loc[meta["group"] == "核心", "feature"].tolist()
if len(CORE) < 3:
    CORE = FEATURES[: min(12, len(FEATURES))]
GROUPS = [g for g in meta["group"].drop_duplicates().tolist() if g != "核心"]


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
        st.checkbox(label, key=key, help=f"特征名：{f}")
        return
    lo, hi = float(row["vmin"]), float(row["vmax"])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        lo, hi = -1e6, 1e6
    step = max((hi - lo) / 1000.0, 1e-4)
    st.number_input(label, min_value=lo, max_value=hi,
                    step=step, key=key,
                    help=f"特征名：{f}；5–95% 范围 "
                         f"{row['q05']:.3g}–{row['q95']:.3g}")


def risk_band(p: float) -> tuple[str, str]:
    pct = card["prediction_percentiles"]
    if p < pct["50"]:
        return "低（相对）", "🟢"
    if p < pct["75"]:
        return "中（相对）", "🟡"
    if p < pct["90"]:
        return "高（相对）", "🟠"
    return "极高（相对）", "🔴"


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


st.title("🫀 心脏外科相关急性肾损伤（CS-AKI）风险计算器")
st.caption(f"研究原型 · 入选模型：{card['model']} · 非医疗器械")

with st.sidebar:
    st.header("使用说明")
    st.markdown(
        "- 输入为 **ICU 入科后首个 24 小时**内最差/均值。\n"
        "- 结局为 **ICU 入科后 7 天内完整 KDIGO AKI**；肌酐基线为"
        "**入院首个肌酐**（无则首个 ICU 肌酐）。\n"
        "- 未测量的项目保持默认值（MIMIC-IV 中位数）。\n"
        "- 概率仅用于研究，**不能替代临床判断**。\n"
        "- 模型在 MIMIC-IV 开发；外部校准、landmark 与公平性结果见"
        "“模型信息”。")
    st.divider()
    ex = st.selectbox("载入示例患者", ["median", "high_risk", "low_risk"],
                      format_func=lambda x: {"median": "中位患者",
                                             "high_risk": "高危示例",
                                             "low_risk": "低危示例"}[x])
    if st.button("应用示例", use_container_width=True):
        load_example(ex)
        st.rerun()
    st.divider()
    st.metric("嵌套 CV AUC", f"{card['nested_cv_auc']:.3f}")
    st.caption(f"95% CI {card['nested_cv_auc_ci'][0]:.3f}–"
               f"{card['nested_cv_auc_ci'][1]:.3f} · "
               f"Brier {card['brier']:.3f}")

ensure_state()

tab_core, tab_all, tab_about = st.tabs(["快速评估（核心变量）", "完整输入", "模型信息"])

with tab_core:
    st.subheader("核心临床变量")
    cols = st.columns(3)
    for i, f in enumerate(CORE):
        with cols[i % 3]:
            widget(f)

with tab_all:
    st.subheader("全部模型输入（未修改项使用默认值）")
    for g in GROUPS:
        feats = meta.loc[meta["group"] == g, "feature"].tolist()
        with st.expander(f"{g}（{len(feats)} 项）", expanded=False):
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
    st.metric("7 天完整 KDIGO AKI 预测概率", f"{100 * p:.1f}%")
    band, emoji = risk_band(p)
    st.markdown(f"### {emoji} 相对风险分层：{band}")
    st.caption(f"分层基于开发队列预测分布：P50={card['prediction_percentiles']['50']:.3f}，"
               f"P75={card['prediction_percentiles']['75']:.3f}，"
               f"P90={card['prediction_percentiles']['90']:.3f}")
with right:
    sv = shap_values(Z)
    unit = SHAP_UNIT.get(ALGO, "model score")
    contrib = pd.DataFrame({
        "变量": [META.loc[f, "label"] for f in FEATURES],
        "输入值": values.iloc[0].values,
        f"SHAP（{unit}）": sv,
    })
    contrib["绝对贡献"] = contrib[f"SHAP（{unit}）"].abs()
    top = contrib.sort_values("绝对贡献", ascending=False).head(12).drop(
        columns="绝对贡献")
    st.subheader("本次预测的主要贡献因素（SHAP）")
    st.dataframe(top, use_container_width=True, hide_index=True)
    if ALGO in ("svm", "mlp"):
        st.caption("SVM/MLP 的 SHAP 值由 PermutationExplainer 近似计算，"
                   "按模型原始输出（decision score 或概率）解释。")

with tab_about:
    st.subheader("模型卡")
    st.write(f"**入选模型**：{card['model']}")
    st.write(f"**可选模型**：{', '.join(card['eligible_models'])}")
    st.write(f"**未通过校准门槛**：{', '.join(card['excluded_models']) or '无'}")
    st.write(f"**结局定义**：{card['outcome_definition']}")
    st.write(f"**开发数据**：{card['trained_on']}")
    st.write(f"**嵌套 CV AUC**：{card['nested_cv_auc']:.4f} "
             f"（{card['nested_cv_auc_ci'][0]:.4f}–{card['nested_cv_auc_ci'][1]:.4f}）")
    st.write(f"**AUPRC**：{card['auprc']:.4f}；**Brier**：{card['brier']:.4f}；"
             f"**校准斜率**：{card['calibration_slope']:.3f}；"
             f"**CITL**：{card['citl']:+.3f}")
    ext = card["external_validation"]
    st.write(f"**外部验证（frozen）**：eICU AUC {ext['eicu']['auc']:.3f}"
             f"（{ext['eicu']['auc_ci'][0]:.3f}–{ext['eicu']['auc_ci'][1]:.3f}）；"
             f"MIMIC-III CareVue AUC "
             f"{ext['mimiciii_overlap_free']['auc']:.3f}"
             f"（{ext['mimiciii_overlap_free']['auc_ci'][0]:.3f}–"
             f"{ext['mimiciii_overlap_free']['auc_ci'][1]:.3f}）")
    st.write(f"**选择规则**：{card['selection_rule']}（结果：{card['selection_reason']}）")
    st.write(f"**Optuna**：{card['optuna']['n_studies']} 个 study × "
             f"{card['optuna']['n_trials_per_study']} trials；"
             f"TPE seed {card['optuna']['seed']}；"
             f"{card['optuna']['pruner']}")
    st.write(f"**部署漂移**：max |Δp| = {card['deploy_drift_max_abs']:.2e}；"
             f"七算法 parity max |Δp| = "
             f"{card['deploy_parity_all7_max_abs']:.2e}")
    st.warning("\n".join(f"- {w}" for w in card["warnings"]))
    st.info("本页面不收集、不上传任何输入数据；所有计算在本地进程内完成。")
