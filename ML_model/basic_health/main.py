# -*- coding: utf-8 -*-
"""
basic_health/main.py
=====================
FastAPI inference server for the Basic Health Mixture-of-Experts (MoE) system.

Loads the single checkpoint saved by basic_health_final.py:
  trained_models/
  └── health_moe_full.pth   ← entire MoE system (all 13 models + metadata)

Run:
    uvicorn main:app --host 0.0.0.0 --port 8004 --reload

Endpoints:
    POST /predict/tabular   — CBC + Kidney + Liver + Thyroid + Urinalysis
                              (returns per-expert results + gated health score)
    POST /predict/ecg       — MIT-BIH ECG signal (187 time-steps)
    POST /predict/xray      — Chest X-ray image (multipart file)
    POST /predict/full      — All tabular experts + ECG + Vision fused via gating
    GET  /health            — liveness check
"""

import io
import json
import base64
import traceback
import warnings
from pathlib import Path
from typing import Optional, List

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
from torchvision import transforms, models as tv_models
from PIL import Image

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
warnings.filterwarnings("ignore")

import subprocess, sys, os

CHECKPOINT_PATH = Path('trained_models/health_moe_full.pth')
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if not os.path.exists(CHECKPOINT_PATH):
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

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="Basic Health MoE Assessor", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Config ──────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURES  (must exactly match basic_health_final.py)
# ─────────────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dims, out_dim, dropout=0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ECGNet(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3), nn.BatchNorm1d(32),  nn.GELU(),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1), nn.BatchNorm1d(256), nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8, 256), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


class VisionExpert(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        base = tv_models.efficientnet_b0(weights=None)   # weights loaded from checkpoint
        self.features    = base.features
        self.pool        = base.avgpool
        self.embed_dim   = base.classifier[1].in_features
        self.classifier  = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.embed_dim, n_classes),
        )

    def forward(self, x):
        f = self.pool(self.features(x)).flatten(1)
        return self.classifier(f)


class GatingNetwork(nn.Module):
    def __init__(self, in_dim, num_experts=7, hidden=128):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(hidden, num_experts), nn.Softmax(dim=-1),
        )
        self.health_head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.gate(x)
        score   = self.health_head(x)
        return weights, score * 100


# ─────────────────────────────────────────────────────────────────────────────
# LOAD CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────
print(f"[INFO] Loading checkpoint from {CHECKPOINT_PATH} ...")

if not CHECKPOINT_PATH.exists():
    raise RuntimeError(
        f"Checkpoint not found: {CHECKPOINT_PATH}\n"
        "Run basic_health_final.py first to generate trained_models/health_moe_full.pth"
    )

ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

# ── Metadata ─────────────────────────────────────────────────────────────────
FEAT = {
    "cbc":       ckpt["cbc_features"],
    "kidney":    ckpt["kid_features"],
    "liver":     ckpt["liv_features"],
    "thyroid":   ckpt["thy_features"],
    "urine":     ckpt["uri_features"],
}
LE_CLASSES = {
    "cbc":    ckpt["cbc_le_classes"],
    "kidney": ckpt["kid_le_classes"],
    "liver":  ckpt["liv_le_classes"],
    "thyroid":ckpt["thy_le_classes"],
    "urine":  ckpt["uri_le_classes"],
}
ECG_CLASSES    = ckpt["ecg_classes"]    # int: 5
XRAY_CLASSES   = ckpt["xray_classes"]  # ['NORMAL','PNEUMONIA']
NUM_EXPERTS    = ckpt["num_experts"]   # 7
IMG_SIZE       = ckpt["img_size"]      # 224
GATE_IN_DIM    = ckpt["gate_in_dim"]

# ── Helper: deserialise joblib bytes ─────────────────────────────────────────
def _from_bytes(b):
    return joblib.load(io.BytesIO(b))

# ── Tabular tree experts ──────────────────────────────────────────────────────
tree_clfs = {
    "cbc":    _from_bytes(ckpt["cbc_clf_bytes"]),
    "kidney": _from_bytes(ckpt["kid_clf_bytes"]),
    "liver":  _from_bytes(ckpt["liv_clf_bytes"]),
    "thyroid":_from_bytes(ckpt["thy_clf_bytes"]),
    "urine":  _from_bytes(ckpt["uri_clf_bytes"]),
}

# ── Scalers ───────────────────────────────────────────────────────────────────
scalers = {
    "cbc":    _from_bytes(ckpt["cbc_scaler_bytes"]),
    "kidney": _from_bytes(ckpt["kid_scaler_bytes"]),
    "liver":  _from_bytes(ckpt["liv_scaler_bytes"]),
    "thyroid":_from_bytes(ckpt["thy_scaler_bytes"]),
    "urine":  _from_bytes(ckpt["uri_scaler_bytes"]),
}

# ── MLP experts ───────────────────────────────────────────────────────────────
def _load_mlp(state_key, n_in, n_out):
    m = MLP(n_in, (256, 128, 64), n_out).to(DEVICE)
    m.load_state_dict(ckpt[state_key])
    m.eval()
    return m

mlp_clfs = {
    "cbc":    _load_mlp("mlp_cbc_state",  len(FEAT["cbc"]),    len(LE_CLASSES["cbc"])),
    "kidney": _load_mlp("mlp_kid_state",  len(FEAT["kidney"]), len(LE_CLASSES["kidney"])),
    "liver":  _load_mlp("mlp_liv_state",  len(FEAT["liver"]),  len(LE_CLASSES["liver"])),
    "thyroid":_load_mlp("mlp_thy_state",  len(FEAT["thyroid"]),len(LE_CLASSES["thyroid"])),
    "urine":  _load_mlp("mlp_uri_state",  len(FEAT["urine"]),  len(LE_CLASSES["urine"])),
}

# ── ECG model ─────────────────────────────────────────────────────────────────
ecg_model = ECGNet(n_classes=ECG_CLASSES).to(DEVICE)
ecg_model.load_state_dict(ckpt["ecg_state"])
ecg_model.eval()

# ── Vision model ─────────────────────────────────────────────────────────────
vision_model = VisionExpert(n_classes=len(XRAY_CLASSES)).to(DEVICE)
vision_model.load_state_dict(ckpt["vision_state"])
vision_model.eval()

# ── Gating network ────────────────────────────────────────────────────────────
gate_model = GatingNetwork(GATE_IN_DIM, num_experts=NUM_EXPERTS).to(DEVICE)
gate_model.load_state_dict(ckpt["gate_state"])
gate_model.eval()

# ── Image transform (val — same as training val_transforms) ──────────────────
xray_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

print("[INFO] All models loaded successfully.")
print(f"[INFO] Experts  : {list(FEAT.keys())} + ECG + Vision + Gating")
print(f"[INFO] Gate dim : {GATE_IN_DIM}")


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _impute_and_scale(values: list, feat_names: list, scaler) -> np.ndarray:
    """Impute missing values (median) and scale — mirrors clean_tabular()."""
    vec = np.array(values, dtype=np.float32).reshape(1, -1)
    # Median imputation: replace nan with 0 (scaler handles centering)
    # We use a SimpleImputer-like approach with the column median stored in scaler

    # imp = SimpleImputer(strategy="median")
    # vec = imp.fit_transform(vec)   # single row — no prior statistics needed for median

    vec = np.nan_to_num(vec, nan=0.0)

    return scaler.transform(vec).astype(np.float32)


def _tabular_expert_proba(name: str, values: list) -> dict:
    """
    Run a single tabular expert (tree + MLP) on one patient row.
    Returns softmax probabilities and predicted class label.
    """
    feat_names = FEAT[name]
    scaler     = scalers[name]
    le_classes = LE_CLASSES[name]
    tree_clf   = tree_clfs[name]
    mlp        = mlp_clfs[name]

    # Align input to feature order — fill missing with nan
    row = []
    val_dict = {f: v for f, v in zip(feat_names, values)}
    for f in feat_names:
        row.append(val_dict.get(f, np.nan))
    # row = values

    X = _impute_and_scale(row, feat_names, scaler)

    # Tree expert
    tree_proba = tree_clf.predict_proba(X)[0].tolist()
    tree_pred_idx = int(np.argmax(tree_proba))
    tree_label = str(le_classes[tree_pred_idx]) if tree_pred_idx < len(le_classes) else str(tree_pred_idx)

    # MLP expert
    with torch.no_grad():
        t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        mlp_proba = torch.softmax(mlp(t), dim=-1).cpu().numpy()[0].tolist()
    mlp_pred_idx = int(np.argmax(mlp_proba))
    mlp_label = str(le_classes[mlp_pred_idx]) if mlp_pred_idx < len(le_classes) else str(mlp_pred_idx)

    # Ensemble: average tree + MLP softmax
    n = min(len(tree_proba), len(mlp_proba))
    ensemble_proba = [(tree_proba[i] + mlp_proba[i]) / 2 for i in range(n)]
    ens_pred_idx = int(np.argmax(ensemble_proba))
    ens_label = str(le_classes[ens_pred_idx]) if ens_pred_idx < len(le_classes) else str(ens_pred_idx)

    return {
        "tree":     {"proba": tree_proba, "prediction": tree_label},
        "mlp":      {"proba": mlp_proba,  "prediction": mlp_label},
        "ensemble": {"proba": ensemble_proba, "prediction": ens_label},
        "proba_for_gating": mlp_proba,   # used to build gating input
    }


def _ecg_proba(signal_187: list) -> dict:
    """Run ECG 1D-CNN on a single 187-sample signal."""
    ECG_RHYTHM_LABELS = {
        0: "Normal",
        1: "Supraventricular (S)",
        2: "Ventricular (V)",
        3: "Fusion (F)",
        4: "Unknown (Q)",
    }
    arr = np.array(signal_187, dtype=np.float32).reshape(1, 1, 187)
    t   = torch.tensor(arr).to(DEVICE)
    with torch.no_grad():
        proba = torch.softmax(ecg_model(t), dim=-1).cpu().numpy()[0].tolist()
    pred_idx = int(np.argmax(proba))
    return {
        "proba":      proba,
        "prediction": ECG_RHYTHM_LABELS.get(pred_idx, str(pred_idx)),
        "class_idx":  pred_idx,
    }


def _xray_proba(image_bytes: bytes) -> dict:
    """Run chest X-ray EfficientNet-B0 on one image."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = xray_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        proba = torch.softmax(vision_model(tensor), dim=-1).cpu().numpy()[0].tolist()
    pred_idx = int(np.argmax(proba))
    return {
        "proba":      proba,
        "prediction": XRAY_CLASSES[pred_idx],
        "class_idx":  pred_idx,
    }


def _gate(expert_proba_list: list) -> dict:
    """
    Concatenate per-expert probability vectors and run through GatingNetwork.
    Returns per-expert gate weights + overall health score (0-100).
    """
    concat = np.concatenate(expert_proba_list, axis=0).astype(np.float32)
    # Pad / truncate to GATE_IN_DIM if needed
    if len(concat) < GATE_IN_DIM:
        concat = np.concatenate([concat, np.zeros(GATE_IN_DIM - len(concat))])
    elif len(concat) > GATE_IN_DIM:
        concat = concat[:GATE_IN_DIM]

    t = torch.tensor(concat, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        weights, score = gate_model(t)
    gate_weights = weights.cpu().numpy()[0].tolist()
    health_score = float(score.cpu().numpy()[0][0])

    return {
        "gate_weights": gate_weights,
        "health_score": round(health_score, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CHART GENERATORS
# ─────────────────────────────────────────────────────────────────────────────

def _to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


EXPERT_LABELS = ["CBC", "Kidney", "Liver", "Thyroid", "Urine", "ECG", "Vision"]
EXPERT_COLORS = ["#3498db","#27ae60","#e74c3c","#9b59b6","#f39c12","#1abc9c","#e67e22"]


def health_gauge_chart(score: float, risk_tier: str) -> str:
    """
    Half-circle gauge matching the paper's Clinical Triage Risk Meter.
    High risk on LEFT (low score), Safe on RIGHT (high score).
    """
    tier_color = {"Low": "#27ae60", "Moderate": "#f39c12", "High": "#e74c3c"}
    fig, ax = plt.subplots(figsize=(6, 3.5), subplot_kw={"projection": "polar"})
    theta_min = np.pi

    def arc(s, e, color):
        t = np.linspace(theta_min + s * np.pi, theta_min + e * np.pi, 60)
        ax.fill_between(t, 0.6, 1.0, color=color, alpha=0.35)

    # Low score = high risk (left), high score = healthy (right)
    arc(0.0,  0.33, "#e74c3c")   # High Risk
    arc(0.33, 0.67, "#f39c12")   # Moderate
    arc(0.67, 1.0,  "#27ae60")   # Low Risk / Healthy

    angle = theta_min + ((100 - score) / 100.0) * np.pi
    ax.annotate("", xy=(angle, 0.85), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="black", lw=2.5))

    ax.set_theta_zero_location("W")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([])
    ax.set_xticks([])

    ax.text(theta_min + 0.17 * np.pi, 0.78, "High Risk", ha="center", fontsize=8, color="#e74c3c")
    ax.text(theta_min + 0.50 * np.pi, 0.78, "Monitor",   ha="center", fontsize=8, color="#f39c12")
    ax.text(theta_min + 0.83 * np.pi, 0.78, "Healthy",   ha="center", fontsize=8, color="#27ae60")

    color = tier_color.get(risk_tier, "#333")
    ax.set_title(f"Health Score: {score:.1f}/100\nRisk Tier: {risk_tier}",
                 fontsize=12, fontweight="bold", color=color, pad=8)
    plt.tight_layout()
    return _to_b64(fig)


def expert_breakdown_chart(expert_results: dict, gate_weights: list) -> str:
    """Bar chart showing each expert's health status + its gate weight."""
    labels  = []
    statuses = []
    weights  = gate_weights if gate_weights else [1 / len(expert_results)] * len(expert_results)

    for i, (name, res) in enumerate(expert_results.items()):
        pred = res.get("ensemble", res.get("tree", {})).get("prediction", "?")
        labels.append(name.capitalize())
        # 1 = healthy/normal/negative, 0 = abnormal/positive
        is_normal = any(kw in str(pred).lower() for kw in ["normal", "healthy", "0", "notckd", "negative"])
        statuses.append(1 if is_normal else 0)

    n = len(labels)
    w = weights[:n] if len(weights) >= n else weights + [0] * (n - len(weights))

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(n)
    bar_colors = ["#27ae60" if s == 1 else "#e74c3c" for s in statuses]
    bars = ax.bar(x, [wi * 100 for wi in w], color=bar_colors, alpha=0.8, width=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Gate Weight (%)")
    ax.set_title("Expert Breakdown — Status & Gating Weight")
    ax.set_ylim(0, max([wi * 100 for wi in w]) * 1.4 + 1)

    for bar, status, lbl in zip(bars, statuses, labels):
        label_text = "Normal" if status == 1 else "Alert"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                label_text, ha="center", va="bottom", fontsize=9,
                color="#27ae60" if status == 1 else "#e74c3c", fontweight="bold")

    green_patch = mpatches.Patch(color="#27ae60", alpha=0.8, label="Normal")
    red_patch   = mpatches.Patch(color="#e74c3c", alpha=0.8, label="Alert")
    ax.legend(handles=[green_patch, red_patch], fontsize=9)
    plt.tight_layout()
    return _to_b64(fig)


def radar_chart(expert_results: dict) -> str:
    """Radar/spider chart of per-expert health probability."""
    labels = [k.capitalize() for k in expert_results.keys()]
    n = len(labels)
    # Health probability = probability of the "normal/healthy" class (class 0)
    health_probs = []
    for res in expert_results.values():
        proba = res.get("ensemble", res.get("tree", {})).get("proba", [0.5, 0.5])
        health_probs.append(float(proba[0]))   # class 0 = normal convention

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    vals   = health_probs + health_probs[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "polar"})
    ax.plot(angles, vals,  color="#3498db", linewidth=2)
    ax.fill(angles, vals,  color="#3498db", alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7)
    ax.set_title("Per-Expert Health Probability", pad=15, fontsize=12)
    plt.tight_layout()
    return _to_b64(fig)


# ─────────────────────────────────────────────────────────────────────────────
# REQUEST SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

class CBCInput(BaseModel):
    """CBC lab values — column names from cbc information.xlsx (after lowercasing)."""
    WBC:  Optional[float] = Field(None, description="White blood cell count (×10³/µL)")
    HGB:  Optional[float] = Field(None, description="Hemoglobin (g/dL)")
    PLT:  Optional[float] = Field(None, description="Platelet count (×10³/µL)")
    RBC:  Optional[float] = Field(None)
    HCT:  Optional[float] = Field(None)
    MCV:  Optional[float] = Field(None)
    MCH:  Optional[float] = Field(None)
    MCHC: Optional[float] = Field(None)
    RDW:  Optional[float] = Field(None)
    MPV:  Optional[float] = Field(None)


class KidneyInput(BaseModel):
    """Kidney disease features (kidney_disease.csv)."""
    age:            Optional[float] = None
    bp:             Optional[float] = Field(None, description="Blood pressure")
    sg:             Optional[float] = Field(None, description="Specific gravity")
    al:             Optional[float] = Field(None, description="Albumin")
    su:             Optional[float] = Field(None, description="Sugar")
    bgr:            Optional[float] = Field(None, description="Blood glucose random")
    bu:             Optional[float] = Field(None, description="Blood urea")
    sc:             Optional[float] = Field(None, description="Serum creatinine")
    sod:            Optional[float] = Field(None, description="Sodium")
    pot:            Optional[float] = Field(None, description="Potassium")
    hemo:           Optional[float] = Field(None, description="Hemoglobin")
    pcv:            Optional[float] = Field(None, description="Packed cell volume")
    wc:             Optional[float] = Field(None, description="White cell count")
    rc:             Optional[float] = Field(None, description="Red cell count")
    rbc:            Optional[float] = None
    pc:             Optional[float] = None
    pcc:            Optional[float] = None
    ba:             Optional[float] = None
    htn:            Optional[float] = None
    dm:             Optional[float] = None
    cad:            Optional[float] = None
    appet:          Optional[float] = None
    pe:             Optional[float] = None
    ane:            Optional[float] = None


class LiverInput(BaseModel):
    """Liver features (Indian Liver Patient Dataset)."""
    age:                        Optional[float] = None
    gender:                     Optional[float] = Field(None, description="0=Female 1=Male")
    total_bilirubin:            Optional[float] = None
    direct_bilirubin:           Optional[float] = None
    alk_phosphotase:            Optional[float] = None
    alanine_aminotransferase:   Optional[float] = None
    aspartate_aminotransferase: Optional[float] = None
    total_proteins:             Optional[float] = None
    albumin:                    Optional[float] = None
    ag_ratio:                   Optional[float] = None


class ThyroidInput(BaseModel):
    """Thyroid features (Thyroid-Dataset.csv). Send all numeric columns after encoding."""
    age:           Optional[float] = None
    sex:           Optional[float] = None
    on_thyroxine:  Optional[float] = None
    tsh:           Optional[float] = None
    t3:            Optional[float] = None
    tt4:           Optional[float] = None
    t4u:           Optional[float] = None
    fti:           Optional[float] = None
    # Add other numeric columns from your thyroid dataset as needed


class UrineInput(BaseModel):
    """Urinalysis features (urinalysis_tests.csv). Send numeric-encoded columns."""
    # Column names depend on your specific urinalysis CSV
    # Add all numeric fields present in uri_features from the checkpoint
    ph:            Optional[float] = None
    specific_gravity: Optional[float] = None
    glucose:       Optional[float] = None
    protein:       Optional[float] = None
    blood:         Optional[float] = None
    leukocytes:    Optional[float] = None
    nitrite:       Optional[float] = None
    urobilinogen:  Optional[float] = None
    bilirubin:     Optional[float] = None
    ketone:        Optional[float] = None


class TabularRequest(BaseModel):
    """Send whichever expert panels you have — omit the others."""
    cbc:     Optional[CBCInput]    = None
    kidney:  Optional[KidneyInput] = None
    liver:   Optional[LiverInput]  = None
    thyroid: Optional[ThyroidInput]= None
    urine:   Optional[UrineInput]  = None
    # ECG signal (187 samples) — optional
    ecg_signal: Optional[List[float]] = Field(None, description="MIT-BIH style 187 time-step ECG signal")


class ECGRequest(BaseModel):
    signal: List[float] = Field(..., description="187 ECG sample values", min_length=187, max_length=187)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: build feature vector from Pydantic model for a given expert
# ─────────────────────────────────────────────────────────────────────────────

def _build_row(pydantic_obj, feat_names: list) -> list:
    """Convert a Pydantic input model to an ordered list matching feat_names."""
    d = pydantic_obj.dict() if pydantic_obj else {}
    return [d.get(f, np.nan) if d.get(f) is not None else np.nan for f in feat_names]


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/predict/tabular")
async def predict_tabular(body: TabularRequest):
    """
    Runs whichever tabular + ECG experts have data supplied.
    Returns per-expert results and the gated health score.
    """
    try:
        expert_results  = {}
        gating_probas   = []   # list of proba vectors for gating concat

        # ── CBC ────────────────────────────────────────────────────────────
        if body.cbc:
            row = _build_row(body.cbc, FEAT["cbc"])
            res = _tabular_expert_proba("cbc", row)
            expert_results["cbc"] = res
            gating_probas.append(np.array(res["proba_for_gating"]))

        # ── Kidney ─────────────────────────────────────────────────────────
        if body.kidney:
            row = _build_row(body.kidney, FEAT["kidney"])
            res = _tabular_expert_proba("kidney", row)
            expert_results["kidney"] = res
            gating_probas.append(np.array(res["proba_for_gating"]))

        # ── Liver ──────────────────────────────────────────────────────────
        if body.liver:
            row = _build_row(body.liver, FEAT["liver"])
            res = _tabular_expert_proba("liver", row)
            expert_results["liver"] = res
            gating_probas.append(np.array(res["proba_for_gating"]))

        # ── Thyroid ────────────────────────────────────────────────────────
        if body.thyroid:
            row = _build_row(body.thyroid, FEAT["thyroid"])
            res = _tabular_expert_proba("thyroid", row)
            expert_results["thyroid"] = res
            gating_probas.append(np.array(res["proba_for_gating"]))

        # ── Urinalysis ─────────────────────────────────────────────────────
        if body.urine:
            row = _build_row(body.urine, FEAT["urine"])
            res = _tabular_expert_proba("urine", row)
            expert_results["urine"] = res
            gating_probas.append(np.array(res["proba_for_gating"]))

        # ── ECG (optional inline) ──────────────────────────────────────────
        ecg_result = None
        if body.ecg_signal and len(body.ecg_signal) == 187:
            ecg_result = _ecg_proba(body.ecg_signal)
            gating_probas.append(np.array(ecg_result["proba"]))

        if not expert_results and not ecg_result:
            raise HTTPException(400, "At least one expert panel or ECG signal must be provided.")

        # ── Gating ────────────────────────────────────────────────────────
        gating_out = _gate(gating_probas) if gating_probas else None
        health_score = gating_out["health_score"] if gating_out else None
        gate_weights = gating_out["gate_weights"] if gating_out else []

        # ── Risk tier ─────────────────────────────────────────────────────
        risk_tier = "Low" if (health_score or 0) >= 67 else ("Moderate" if (health_score or 0) >= 34 else "High")

        # ── Clinical flags ────────────────────────────────────────────────
        flags = []
        if body.cbc:
            cbc_d = body.cbc.dict()
            if cbc_d.get("WBC") and (cbc_d["WBC"] < 4.5 or cbc_d["WBC"] > 11.0):
                flags.append(f"⚠️ WBC out of normal range ({cbc_d['WBC']:.1f} ×10³/µL)")
            if cbc_d.get("HGB") and (cbc_d["HGB"] < 12.0 or cbc_d["HGB"] > 17.5):
                flags.append(f"⚠️ Hemoglobin out of normal range ({cbc_d['HGB']:.1f} g/dL)")

        # ── Charts ────────────────────────────────────────────────────────
        gauge_b64    = health_gauge_chart(health_score or 50, risk_tier)
        breakdown_b64 = expert_breakdown_chart(expert_results, gate_weights)
        radar_b64    = radar_chart(expert_results) if len(expert_results) >= 3 else None

        return {
            "health_score":    health_score,
            "risk_tier":       risk_tier,
            "gate_weights":    gate_weights,
            "expert_results":  {
                k: {
                    "tree_prediction":     v["tree"]["prediction"],
                    "mlp_prediction":      v["mlp"]["prediction"],
                    "ensemble_prediction": v["ensemble"]["prediction"],
                    "ensemble_proba":      v["ensemble"]["proba"],
                }
                for k, v in expert_results.items()
            },
            "ecg_result":      ecg_result,
            "clinical_flags":  flags,
            "gauge_chart":     gauge_b64,
            "breakdown_chart": breakdown_b64,
            "radar_chart":     radar_b64,
        }

    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Prediction error: {exc}")


@app.post("/predict/ecg")
async def predict_ecg(body: ECGRequest):
    """Run ECG 1D-CNN on a single 187-sample signal."""
    try:
        result = _ecg_proba(body.signal)
        return result
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"ECG prediction error: {exc}")


@app.post("/predict/xray")
async def predict_xray(file: UploadFile = File(...)):
    """Run Chest X-ray EfficientNet-B0 on an uploaded image file."""
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(400, "File must be an image (jpg/png)")
        image_bytes = await file.read()
        result = _xray_proba(image_bytes)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"X-ray prediction error: {exc}")


@app.post("/predict/full")
async def predict_full(
    cbc_wbc:    Optional[float] = None,
    cbc_hgb:    Optional[float] = None,
    cbc_plt:    Optional[float] = None,
    kidney_age: Optional[float] = None,
    kidney_sc:  Optional[float] = None,
    kidney_hemo: Optional[float]= None,
    liver_total_bilirubin: Optional[float] = None,
    liver_albumin: Optional[float] = None,
    ecg_signal: Optional[str]   = None,   # JSON array string of 187 floats
    xray_file:  Optional[UploadFile] = File(None),
):
    """
    Convenience endpoint: accepts the most common fields across all experts
    plus optional ECG JSON string and optional X-ray image file.
    Use /predict/tabular for full field control.
    """
    try:
        all_probas = []
        expert_results = {}

        # CBC
        if any(v is not None for v in [cbc_wbc, cbc_hgb, cbc_plt]):
            row = [cbc_wbc or np.nan, cbc_hgb or np.nan, cbc_plt or np.nan]
            # Pad to match feat length
            row += [np.nan] * max(0, len(FEAT["cbc"]) - len(row))
            res = _tabular_expert_proba("cbc", row[:len(FEAT["cbc"])])
            expert_results["cbc"] = res
            all_probas.append(np.array(res["proba_for_gating"]))

        # Kidney
        if any(v is not None for v in [kidney_age, kidney_sc, kidney_hemo]):
            row = [np.nan] * len(FEAT["kidney"])
            feat_map = {"age": kidney_age, "sc": kidney_sc, "hemo": kidney_hemo}
            for fname, val in feat_map.items():
                if fname in FEAT["kidney"] and val is not None:
                    row[FEAT["kidney"].index(fname)] = val
            res = _tabular_expert_proba("kidney", row)
            expert_results["kidney"] = res
            all_probas.append(np.array(res["proba_for_gating"]))

        # Liver
        if any(v is not None for v in [liver_total_bilirubin, liver_albumin]):
            row = [np.nan] * len(FEAT["liver"])
            feat_map = {"total_bilirubin": liver_total_bilirubin, "albumin": liver_albumin}
            for fname, val in feat_map.items():
                if fname in FEAT["liver"] and val is not None:
                    row[FEAT["liver"].index(fname)] = val
            res = _tabular_expert_proba("liver", row)
            expert_results["liver"] = res
            all_probas.append(np.array(res["proba_for_gating"]))

        # ECG
        ecg_result = None
        if ecg_signal:
            sig = json.loads(ecg_signal)
            if len(sig) == 187:
                ecg_result = _ecg_proba(sig)
                all_probas.append(np.array(ecg_result["proba"]))

        # X-ray
        xray_result = None
        if xray_file:
            image_bytes = await xray_file.read()
            xray_result = _xray_proba(image_bytes)
            all_probas.append(np.array(xray_result["proba"]))

        if not all_probas:
            raise HTTPException(400, "No data provided.")

        gating_out   = _gate(all_probas)
        health_score = gating_out["health_score"]
        gate_weights = gating_out["gate_weights"]
        risk_tier    = "Low" if health_score >= 67 else ("Moderate" if health_score >= 34 else "High")

        gauge_b64     = health_gauge_chart(health_score, risk_tier)
        breakdown_b64 = expert_breakdown_chart(expert_results, gate_weights) if expert_results else None

        return {
            "health_score":    health_score,
            "risk_tier":       risk_tier,
            "gate_weights":    gate_weights,
            "expert_results":  {k: {"prediction": v["ensemble"]["prediction"]} for k, v in expert_results.items()},
            "ecg_result":      ecg_result,
            "xray_result":     xray_result,
            "gauge_chart":     gauge_b64,
            "breakdown_chart": breakdown_b64,
        }

    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Full prediction error: {exc}")


@app.get("/health")
def health():
    return {
        "status":        "ok",
        "model":         "BasicHealth-MixtureOfExperts",
        "experts":       list(FEAT.keys()) + ["ECG", "Vision", "Gating"],
        "num_experts":   NUM_EXPERTS,
        "gate_in_dim":   GATE_IN_DIM,
        "ecg_classes":   ECG_CLASSES,
        "xray_classes":  XRAY_CLASSES,
        "device":        str(DEVICE),
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8004)))