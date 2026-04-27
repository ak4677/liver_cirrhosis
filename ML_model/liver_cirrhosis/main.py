# -*- coding: utf-8 -*-
"""
liver_cirrhosis/main.py
========================
FastAPI inference server for Liver Cirrhosis Risk Assessment.

Generated artifacts expected in OUTPUT_DIR (liver_outputs/):
  ├── liver_tabnet.pth          ← TabNet model (PRIMARY — renamed from .zip)
  ├── ensemble_backup.pkl       ← XGB + LGBM + CatBoost fallback
  ├── knn_imputer.pkl           ← KNNImputer  (fit on train only)
  ├── robust_scaler.pkl         ← RobustScaler (fit on train only)
  ├── calibrator.pkl            ← LogisticRegression probability calibrator
  ├── shap_explainer.pkl        ← SHAP TreeExplainer on XGB component
  ├── feature_config.json       ← FEAT_COLS list, best_model name, test_auc
  └── threshold.json            ← Optimal Youden-J threshold + sensitivity/specificity

Run:
    uvicorn main:app --host 0.0.0.0 --port 8002 --reload

Endpoints:
    POST /predict   — accepts JSON lab values, returns risk + SHAP charts
    GET  /health    — liveness + loaded model info
"""

import io
import json
import base64
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import subprocess, sys, os
import uvicorn

OUTPUT_DIR = Path("liver_outputs") 
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if not os.path.exists(OUTPUT_DIR):
    try:
        print("Downloading model...")
        subprocess.run(
            [sys.executable, os.path.join(ROOT_DIR, "download_model.py")],
            check=True
        )
    except Exception as e:
        print("Model download failed:", e)
else:
    print("Model already exists. Skipping download.")

warnings.filterwarnings("ignore")

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="Liver Cirrhosis Risk Assessor", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Paths ───────────────────────────────────────────────────────────────────
  # folder where liver_final.py saved all artifacts

# ─── Load all artifacts once at startup ──────────────────────────────────────
print("[INFO] Loading liver cirrhosis pipeline artifacts...")

try:
    # 1. Feature config — tells us exact feature order used during training
    with open(OUTPUT_DIR / "feature_config.json") as f:
        feat_cfg = json.load(f)

    FEAT_COLS  = feat_cfg["feature_cols"]
    BEST_MODEL = feat_cfg.get("best_model", "TabNet")
    TEST_AUC   = feat_cfg.get("test_auc", None)

    # 2. Optimal threshold from Youden's J
    with open(OUTPUT_DIR / "threshold.json") as f:
        thresh_cfg = json.load(f)

    THRESHOLD   = thresh_cfg["threshold"]
    SENSITIVITY = thresh_cfg.get("sensitivity")
    SPECIFICITY = thresh_cfg.get("specificity")

    # 3. Preprocessing pipeline
    imputer    = joblib.load(OUTPUT_DIR / "knn_imputer.pkl")
    scaler     = joblib.load(OUTPUT_DIR / "robust_scaler.pkl")
    calibrator = joblib.load(OUTPUT_DIR / "calibrator.pkl")

    # 4. Primary model — TabNet
    #    liver_final.py saves base + ".zip" then renames to ".pth"
    #    TabNet's load_model() expects path WITHOUT extension (appends .zip internally)
    primary_model = None
    tabnet_pth = OUTPUT_DIR / "liver_tabnet.pth"
    if tabnet_pth.exists():
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
            primary_model = TabNetClassifier()
            # Pass path without extension — TabNet appends .zip
            primary_model.load_model(str(tabnet_pth.with_suffix("")))
            print(f"[INFO] TabNet loaded from {tabnet_pth}")
        except Exception as e:
            print(f"[WARN] TabNet load failed: {e}  →  will use ensemble fallback")
            primary_model = None

    # 5. Ensemble backup (also used for SHAP regardless of primary model)
    ensemble_data = joblib.load(OUTPUT_DIR / "ensemble_backup.pkl")
    xgb_model     = ensemble_data["xgb"]
    lgbm_model    = ensemble_data["lgbm"]
    cat_model     = ensemble_data["cat"]

    # 6. SHAP explainer (built on XGB component in Block 14)
    shap_explainer = joblib.load(OUTPUT_DIR / "shap_explainer.pkl")

    print(f"[INFO] Best model       : {BEST_MODEL}")
    print(f"[INFO] Feature count    : {len(FEAT_COLS)}")
    print(f"[INFO] Feature list     : {FEAT_COLS}")
    print(f"[INFO] Optimal threshold: {THRESHOLD:.4f}")
    print(f"[INFO] Test AUC         : {TEST_AUC}")
    print(f"[INFO] TabNet loaded    : {primary_model is not None}")

except FileNotFoundError as e:
    raise RuntimeError(
        f"Required artifact missing: {e}\n"
        f"Run liver_final.py first to generate all files in '{OUTPUT_DIR}/'."
    )


# ─── Feature engineering ─────────────────────────────────────────────────────
# Must exactly mirror Block 6 of liver_final.py — same 10 composite scores,
# same clip bounds, same column names.
def engineer_features(raw: dict) -> np.ndarray:
    """
    Takes the raw dict sent by the backend, computes all engineered features,
    and returns a float32 vector aligned to FEAT_COLS order.
    Any field not supplied → np.nan (handled by KNNImputer downstream).
    """
    eps = 1e-6

    def g(k):
        v = raw.get(k)
        return float(v) if v is not None else np.nan

    # Raw inputs
    age            = g("Age")
    sex            = g("Sex")            # 0=Male 1=Female
    bilirubin      = g("Bilirubin")
    albumin        = g("Albumin")
    ast            = g("AST")
    alt            = g("ALT")
    alk_phos       = g("Alk_Phos")
    platelets      = g("Platelets")
    triglycerides  = g("Triglycerides")
    copper         = g("Copper")
    prothrombin    = g("Prothrombin")
    ascites        = g("Ascites")
    hepatomegaly   = g("Hepatomegaly")
    spiders        = g("Spiders")
    edema          = g("Edema")
    bmi            = g("BMI")
    sodium         = g("Sodium")
    creatinine     = g("Creatinine")
    total_protein  = g("Total_Protein")
    drinks_per_day = g("Drinks_per_day")
    ever_smoked    = g("Ever_smoked")
    diabetes       = g("Diabetes")
    wbc            = g("WBC")
    hemoglobin     = g("Hemoglobin")
    waist_cm       = g("Waist_cm")
    ag_ratio       = g("AG_Ratio")

    def has(*keys):
        return not any(np.isnan(v) for v in keys)

    # ── 1. FIB-4 [Age × AST / (PLT × √ALT)] ─────────────────────────────────
    fib4 = np.clip(
        (age * ast) / (platelets * np.sqrt(max(alt, 1) + eps)), 0, 20
    ) if has(age, ast, alt, platelets) else np.nan

    # ── 2. APRI [(AST/40) / PLT × 100] ───────────────────────────────────────
    apri = np.clip(
        (ast / 40) / (platelets + eps) * 100, 0, 30
    ) if has(ast, platelets) else np.nan

    # ── 3. De Ritis [AST/ALT] ────────────────────────────────────────────────
    de_ritis = np.clip(
        ast / (alt + eps), 0, 10
    ) if has(ast, alt) else np.nan

    # ── 4. MELD-Na ────────────────────────────────────────────────────────────
    if has(bilirubin, creatinine, sodium):
        inr = np.clip(prothrombin / 11.0, 1, 4) if has(prothrombin) else 1.5
        meld = (3.78 * np.log(max(bilirubin, 1) + eps)
                + 11.2 * np.log(inr + eps)
                + 9.57 * np.log(max(creatinine, 1) + eps)
                + 6.43)
        na_adj = np.clip(sodium, 125, 137)
        meld_na = np.clip(
            meld + 1.32 * (137 - na_adj) - 0.24 * (137 - na_adj) * meld / 100,
            6, 40
        )
    else:
        meld_na = np.nan

    # ── 5. ALBI ───────────────────────────────────────────────────────────────
    if has(albumin, bilirubin):
        bili_u = bilirubin * 17.1
        albi = np.clip(
            np.log10(max(bili_u, 1) + eps) * 0.66 + albumin * 10 * (-0.085),
            -5, 0
        )
        albi_grade = 1.0 if albi <= -2.60 else (2.0 if albi <= -1.39 else 3.0)
    else:
        albi = np.nan
        albi_grade = np.nan

    # ── 6. Child-Pugh proxy ───────────────────────────────────────────────────
    if has(bilirubin, albumin):
        cp  = 0.0
        cp += 1 if bilirubin < 2 else (2 if bilirubin < 3 else 3)
        cp += 1 if albumin > 3.5  else (2 if albumin > 2.8  else 3)
        if has(ascites): cp += 1 if ascites == 0 else (2 if ascites < 1 else 3)
        if has(edema):   cp += 1 if edema   == 0 else (2 if edema   < 1 else 3)
        child_pugh = cp
    else:
        child_pugh = np.nan

    # ── 7. Symptom burden (0-4) ───────────────────────────────────────────────
    symp_vals = [v for v in [ascites, hepatomegaly, spiders, edema] if not np.isnan(v)]
    symptom_burden = np.clip(sum(symp_vals), 0, 4) if symp_vals else np.nan

    # ── 8. eGFR (CKD-EPI) ────────────────────────────────────────────────────
    if has(creatinine, age, sex):
        k   = 0.7 if sex == 1 else 0.9
        a   = -0.241 if sex == 1 else -0.302
        crk = creatinine / k
        egfr = np.clip(
            142 * min(crk, 1)**a * max(crk, 1)**(-1.2)
            * (0.9938**age)
            * (1.012 if sex == 1 else 1.0),
            5, 150
        )
    else:
        egfr = np.nan

    # ── 9. AST / Platelet ─────────────────────────────────────────────────────
    ast_plt = np.clip(ast / (platelets + eps), 0, 50) if has(ast, platelets) else np.nan

    # ── 10. Bili / Albumin ────────────────────────────────────────────────────
    bili_alb = np.clip(bilirubin / (albumin + eps), 0, 50) if has(bilirubin, albumin) else np.nan

    # ── Full feature dict ─────────────────────────────────────────────────────
    all_feats = {
        # Raw
        "Age": age, "Sex": sex, "Bilirubin": bilirubin, "Albumin": albumin,
        "AST": ast, "ALT": alt, "Alk_Phos": alk_phos, "Platelets": platelets,
        "Triglycerides": triglycerides, "Copper": copper, "Prothrombin": prothrombin,
        "Ascites": ascites, "Hepatomegaly": hepatomegaly, "Spiders": spiders, "Edema": edema,
        "BMI": bmi, "Sodium": sodium, "Creatinine": creatinine,
        "Total_Protein": total_protein, "Drinks_per_day": drinks_per_day,
        "Ever_smoked": ever_smoked, "Diabetes": diabetes,
        "WBC": wbc, "Hemoglobin": hemoglobin, "Waist_cm": waist_cm, "AG_Ratio": ag_ratio,
        # Engineered
        "FIB4": fib4, "APRI": apri, "De_Ritis": de_ritis, "MELD_Na": meld_na,
        "ALBI": albi, "ALBI_grade": albi_grade, "Child_Pugh": child_pugh,
        "Symptom_Burden": symptom_burden, "eGFR": egfr,
        "AST_PLT": ast_plt, "Bili_Alb": bili_alb,
    }

    # Align to exact FEAT_COLS order from feature_config.json
    return np.array([all_feats.get(f, np.nan) for f in FEAT_COLS], dtype=np.float32)


# ─── Prediction core ─────────────────────────────────────────────────────────
def run_pipeline(feat_vec: np.ndarray):
    """impute → scale → predict → calibrate"""
    X = feat_vec.reshape(1, -1)
    X_imp   = imputer.transform(X)
    X_sc    = scaler.transform(X_imp).astype(np.float32)

    if primary_model is not None and BEST_MODEL == "TabNet":
        raw_prob = float(primary_model.predict_proba(X_sc)[0, 1])
    else:
        p_xgb  = float(xgb_model.predict_proba(X_sc)[0, 1])
        p_lgbm = float(lgbm_model.predict_proba(X_sc)[0, 1])
        p_cat  = float(cat_model.predict_proba(X_sc)[0, 1])
        raw_prob = (p_xgb + p_lgbm + p_cat) / 3.0

    cal_prob = float(calibrator.predict_proba([[raw_prob]])[0, 1])
    return cal_prob, X_sc, X_imp[0]   # cal_prob, scaled array, imputed (for display)


# ─── Chart builders ──────────────────────────────────────────────────────────
def _to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def shap_bar_chart(sv: np.ndarray, feat_names: list) -> str:
    indices = np.argsort(np.abs(sv))[::-1][:10]
    names   = [feat_names[i] for i in reversed(indices)]
    vals    = [float(sv[i])   for i in reversed(indices)]
    colors  = ["#e74c3c" if v > 0 else "#3498db" for v in vals]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, [abs(v) for v in vals], color=colors)
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title("Liver Cirrhosis — Feature Importance")
    ax.legend(handles=[
        mpatches.Patch(color="#e74c3c", label="Increases risk"),
        mpatches.Patch(color="#3498db", label="Decreases risk"),
    ], fontsize=8)
    plt.tight_layout()
    return _to_b64(fig)


def shap_waterfall_chart(sv: np.ndarray, base_val: float,
                          feat_names: list, feat_vals: np.ndarray,
                          risk_pct: float) -> str:
    indices = np.argsort(np.abs(sv))[::-1][:10]
    sv_top  = sv[indices]
    fv_top  = feat_vals[indices]
    fn_top  = [feat_names[i] for i in indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    running = base_val
    for i, (s, f, name) in enumerate(zip(sv_top, fv_top, fn_top)):
        color = "#e74c3c" if s > 0 else "#3498db"
        ax.barh(i, s, left=running, color=color, edgecolor="white", height=0.6)
        ax.text(running + s / 2, i, f"{s:+.3f}",
                va="center", ha="center", fontsize=8, color="white", fontweight="bold")
        running += s

    ax.set_yticks(range(len(fn_top)))
    ax.set_yticklabels([f"{n} = {v:.2f}" for n, v in zip(fn_top, fv_top)], fontsize=9)
    ax.axvline(base_val, color="gray",  linestyle="--", linewidth=1,   label="base value")
    ax.axvline(running,  color="black", linestyle="-",  linewidth=1.5, label=f"f(x) = {running:.3f}")
    ax.set_xlabel("Model output (log-odds)")
    ax.set_title(f"Diagnostic Rationale — Why risk is {risk_pct:.1f}%")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return _to_b64(fig)


def risk_gauge_chart(risk_pct: float, decision: str) -> str:
    fig, ax = plt.subplots(figsize=(6, 3.5), subplot_kw={"projection": "polar"})
    theta_min = np.pi

    def arc(s, e, color):
        t = np.linspace(theta_min + s * np.pi, theta_min + e * np.pi, 60)
        ax.fill_between(t, 0.6, 1.0, color=color, alpha=0.35)

    arc(0.0, 0.4, "#27ae60")
    arc(0.4, 0.7, "#f39c12")
    arc(0.7, 1.0, "#e74c3c")

    angle = theta_min + (risk_pct / 100.0) * np.pi
    ax.annotate("", xy=(angle, 0.85), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="black", lw=2.5))

    ax.set_theta_zero_location("W")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.text(theta_min + 0.20 * np.pi, 0.78, "Safe",      ha="center", fontsize=9, color="#27ae60")
    ax.text(theta_min + 0.55 * np.pi, 0.78, "Monitor",   ha="center", fontsize=9, color="#f39c12")
    ax.text(theta_min + 0.85 * np.pi, 0.78, "High Risk", ha="center", fontsize=9, color="#e74c3c")

    color = "#e74c3c" if decision == "POSITIVE" else "#27ae60"
    ax.set_title(f"Cirrhosis Risk: {risk_pct:.1f}%\n{decision}",
                 fontsize=13, fontweight="bold", color=color, pad=10)
    plt.tight_layout()
    return _to_b64(fig)


# ─── Request schema ───────────────────────────────────────────────────────────
class LiverInput(BaseModel):
    # Core labs — send what you have; everything else is KNN-imputed
    Age:            Optional[float] = Field(None, description="Age in years")
    Sex:            Optional[float] = Field(None, description="0=Male  1=Female")
    Bilirubin:      Optional[float] = Field(None, description="Serum bilirubin (mg/dL)")
    Albumin:        Optional[float] = Field(None, description="Serum albumin (g/dL)")
    AST:            Optional[float] = Field(None, description="AST / SGOT (U/L)")
    ALT:            Optional[float] = Field(None, description="ALT (U/L)")
    Alk_Phos:       Optional[float] = Field(None, description="Alkaline phosphatase (U/L)")
    Platelets:      Optional[float] = Field(None, description="Platelet count ×10³/µL")
    Triglycerides:  Optional[float] = Field(None, description="Triglycerides (mg/dL)")
    Copper:         Optional[float] = Field(None, description="Urine copper (µg/day)")
    Prothrombin:    Optional[float] = Field(None, description="Prothrombin time (sec)")
    Sodium:         Optional[float] = Field(None, description="Serum sodium (mEq/L)")
    Creatinine:     Optional[float] = Field(None, description="Serum creatinine (mg/dL)")
    BMI:            Optional[float] = Field(None, description="Body mass index")
    Ascites:        Optional[float] = Field(None, description="0=No  1=Yes")
    Hepatomegaly:   Optional[float] = Field(None, description="0=No  1=Yes")
    Spiders:        Optional[float] = Field(None, description="Spider angiomata 0=No 1=Yes")
    Edema:          Optional[float] = Field(None, description="0=No 0.5=Slight 1=Yes")
    Total_Protein:  Optional[float] = Field(None)
    AG_Ratio:       Optional[float] = Field(None)
    WBC:            Optional[float] = Field(None)
    Hemoglobin:     Optional[float] = Field(None)
    Drinks_per_day: Optional[float] = Field(None)
    Ever_smoked:    Optional[float] = Field(None, description="0=No 1=Yes")
    Diabetes:       Optional[float] = Field(None, description="0=No 0.5=Pre 1=Yes")
    Waist_cm:       Optional[float] = Field(None)


# ─── POST /predict ────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(body: LiverInput):
    try:
        raw = body.dict()

        # 1. Build feature vector
        feat_vec = engineer_features(raw)

        # 2. Run the full pipeline
        cal_prob, X_scaled, X_imputed = run_pipeline(feat_vec)

        risk_pct   = round(cal_prob * 100, 1)
        decision   = "POSITIVE" if cal_prob >= THRESHOLD else "NEGATIVE"
        risk_label = "High" if cal_prob >= 0.70 else ("Moderate" if cal_prob >= 0.40 else "Low")

        # 3. SHAP — always on XGB component (TreeExplainer compatible)
        sv_raw = shap_explainer.shap_values(X_scaled)
        sv = sv_raw[1][0] if isinstance(sv_raw, list) else sv_raw[0]

        base_val = float(
            shap_explainer.expected_value[1]
            if isinstance(shap_explainer.expected_value, (list, np.ndarray))
            else shap_explainer.expected_value
        )

        top_idx = np.argsort(np.abs(sv))[::-1][:10]
        top_features = {
            FEAT_COLS[i]: {
                "value":      round(float(X_imputed[i]), 4),
                "shap_value": round(float(sv[i]), 4),
                "direction":  "increases risk" if sv[i] > 0 else "decreases risk",
            }
            for i in top_idx
        }

        # 4. Charts
        bar_b64       = shap_bar_chart(sv, FEAT_COLS)
        waterfall_b64 = shap_waterfall_chart(sv, base_val, FEAT_COLS, X_imputed, risk_pct)
        gauge_b64     = risk_gauge_chart(risk_pct, decision)

        # 5. Critical value flags
        flags = []
        if raw.get("Bilirubin")   and raw["Bilirubin"]   > 10.0: flags.append("🚨 CRITICAL BILIRUBIN (>10.0 mg/dL)")
        if raw.get("Albumin")     and raw["Albumin"]     < 2.5:  flags.append("🚨 CRITICAL LOW ALBUMIN (<2.5 g/dL)")
        if raw.get("Platelets")   and raw["Platelets"]   < 50.0: flags.append("🚨 CRITICAL THROMBOCYTOPENIA (<50 ×10³/µL)")
        if raw.get("Prothrombin") and raw["Prothrombin"] > 18.0: flags.append("🚨 CRITICAL PROTHROMBIN TIME (>18.0 sec)")

        return {
            "prediction":        1 if decision == "POSITIVE" else 0,
            "decision":          decision,
            "risk_label":        risk_label,
            "risk_probability":  round(cal_prob, 4),
            "risk_percentage":   risk_pct,
            "threshold_used":    round(THRESHOLD, 4),
            "sensitivity":       SENSITIVITY,
            "specificity":       SPECIFICITY,
            "model_used":        BEST_MODEL,
            "top_features":      top_features,
            "clinical_flags":    flags,
            "shap_bar_chart":    bar_b64,       # base64 PNG
            "shap_waterfall":    waterfall_b64, # base64 PNG
            "gauge_chart":       gauge_b64,     # base64 PNG
        }

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Prediction error: {exc}")


# ─── GET /health ─────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":        "ok",
        "model":         "LiverCirrhosis-TabNet+Ensemble",
        "best_model":    BEST_MODEL,
        "test_auc":      TEST_AUC,
        "n_features":    len(FEAT_COLS),
        "threshold":     round(THRESHOLD, 4),
        "tabnet_loaded": primary_model is not None,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8002)))