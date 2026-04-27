# -*- coding: utf-8 -*-
"""
skin_cancer/main.py
====================
FastAPI inference server for Skin Cancer Classification.

Saved artifact from skinml.py training:
    best_skin_cancer_model.pth   ← plain PyTorch state dict (model.state_dict())

Architecture: SkinCancerHybrid (EfficientNet-B0 backbone + 4-layer ViT encoder)
Outputs:
    - Binary head  : Benign (0) / Malignant (1)
    - Multi-class head : 7-class diagnosis (akiec, bcc, bkl, df, mel, nv, vasc)
    - GradCAM overlay  : heatmap on the EfficientNet-B0 final feature layer

Run:
    uvicorn main:app --host 0.0.0.0 --port 8001 --reload

Endpoints:
    POST /predict   — accepts image file upload, returns full prediction + GradCAM
    GET  /health    — liveness check
"""

import io
import base64
import traceback
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
warnings.filterwarnings("ignore")

import subprocess, sys, os

MODEL_PATH = Path("best_skin_cancer_model.pth")   # saved by skinml.py training loop
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if not os.path.exists(MODEL_PATH):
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
app = FastAPI(title="Skin Cancer Classifier", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Config ──────────────────────────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Class mappings (must exactly match skinml.py) ───────────────────────────
CLASS_INDEX = {
    'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3,
    'mel': 4, 'nv': 5, 'vasc': 6
}
# Sorted by index value → class name lookup by position
CLASS_NAMES = [k for k, v in sorted(CLASS_INDEX.items(), key=lambda x: x[1])]

CLASS_DESCRIPTIONS = {
    'akiec': 'Actinic Keratoses (Pre-cancerous)',
    'bcc':   'Basal Cell Carcinoma',
    'bkl':   'Benign Keratosis',
    'df':    'Dermatofibroma',
    'mel':   'Melanoma',
    'nv':    'Melanocytic Nevi',
    'vasc':  'Vascular Lesion',
}

# Binary mapping used during training — malignant classes
MALIGNANT_CLASSES = {'akiec', 'bcc', 'mel'}

BINARY_MAPPING = {
    'akiec': 1, 'bcc': 1, 'bkl': 0, 'df': 0,
    'mel': 1, 'nv': 0, 'vasc': 0
}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURE
# Must exactly match the SkinCancerHybrid class in skinml.py
# ─────────────────────────────────────────────────────────────────────────────
class SkinCancerHybrid(nn.Module):
    def __init__(self, num_classes_binary=1, num_classes_multi=7, embed_dim=768):
        super(SkinCancerHybrid, self).__init__()

        # 1. THE BACKBONE (CNN) - EfficientNet B0
        weights = models.EfficientNet_B0_Weights.DEFAULT
        self.backbone = models.efficientnet_b0(weights=weights)

        # Alias used by GradCAM: target_layer = model.backbone_features[-1]
        self.backbone_features = self.backbone.features

        # 2. THE BRIDGE (CNN -> ViT)
        # EfficientNet output: (Batch, 1280, 7, 7) → project to embed_dim
        self.projection = nn.Conv2d(1280, embed_dim, kernel_size=1)

        # 3. THE TRANSFORMER (ViT)
        # 4 Heads, 4 Layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4,
            dim_feedforward=2048, dropout=0.1,
            activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # Learnable positional embedding: 7×7 = 49 patches
        self.pos_embedding = nn.Parameter(torch.randn(1, 49, embed_dim))

        # 4. THE DUAL HEADS (Multi-Task)

        # Head A: Clinical Screening (Benign vs Malignant)
        self.binary_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes_binary)
        )

        # Head B: Diagnostic Classification (7 Classes)
        self.multi_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes_multi)
        )

    def forward(self, x):
        # [B, 3, 224, 224] → [B, 1280, 7, 7]
        x = self.backbone_features(x)

        # [B, 1280, 7, 7] → [B, embed_dim, 7, 7] → [B, 49, embed_dim]
        x = self.projection(x)
        x = x.flatten(2).transpose(1, 2)

        # Add positional embedding and encode
        x = x + self.pos_embedding
        x = self.transformer(x)

        # Global Average Pool: [B, 49, embed_dim] → [B, embed_dim]
        x = x.mean(dim=1)

        out_binary = self.binary_head(x)
        out_multi  = self.multi_head(x)

        return out_multi, out_binary


# ─────────────────────────────────────────────────────────────────────────────
# GRADCAM
# Exactly mirrors the GradCAM class in skinml.py.
# Initialized ONCE at startup — registering hooks inside the endpoint causes
# N hook pairs after N requests, corrupting gradients and leaking memory.
# ─────────────────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model      = model
        self.gradients  = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Must be called OUTSIDE torch.no_grad() — score.backward() needs
        a live autograd graph.
        Returns a [H, W] float32 array normalised to [0, 1].
        """
        self.model.eval()
        self.model.zero_grad()

        out_multi, _ = self.model(input_tensor)
        score = out_multi[0, class_idx]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("GradCAM hooks did not fire — check target_layer")

        # Weight each activation channel by its global-average gradient
        weights = self.gradients.mean(dim=(1, 2), keepdim=True)   # [C, 1, 1]
        cam     = (weights * self.activations).sum(dim=0)          # [H, W]
        cam     = torch.nn.functional.relu(cam)
        cam     = cam - cam.min()
        cam     = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu().numpy()                          # [H, W]


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL AT STARTUP
# ─────────────────────────────────────────────────────────────────────────────
print(f"[INFO] Loading model from {MODEL_PATH} ...")
if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model file not found: {MODEL_PATH}\n"
        "Run skinml.py training first. It saves best_skin_cancer_model.pth "
        "when validation binary accuracy improves."
    )

model = SkinCancerHybrid()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print(f"[INFO] Model loaded on {DEVICE}")

# Single GradCAM instance for the entire server lifetime
# target = last block of EfficientNet-B0 features (same layer used in skinml.py demo)
target_layer = model.backbone_features[-1]
grad_cam     = GradCAM(model, target_layer)
print("[INFO] GradCAM initialized on backbone_features[-1]")


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE TRANSFORM
# Must exactly match val_transforms in skinml.py (no augmentation)
# ─────────────────────────────────────────────────────────────────────────────
infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ─────────────────────────────────────────────────────────────────────────────
# GRADCAM OVERLAY BUILDER
# Matches the overlay logic in skinml.py's visualize_prediction()
# ─────────────────────────────────────────────────────────────────────────────
def build_gradcam_overlay_b64(cam_map: np.ndarray, original_np: np.ndarray) -> str:
    """
    Blends the GradCAM heatmap over the original image.
    Returns a base64-encoded PNG string.
    """
    # Collapse to 2D if needed
    if cam_map.ndim == 3:
        cam_map = cam_map.mean(axis=0)
    cam_map = cam_map.squeeze()

    # Normalise safely
    cam_min, cam_max = cam_map.min(), cam_map.max()
    if cam_max - cam_min > 1e-8:
        cam_map = (cam_map - cam_min) / (cam_max - cam_min)
    else:
        cam_map = np.zeros_like(cam_map)

    # Resize to 224×224 and apply JET colormap (matches cv2.COLORMAP_JET in skinml.py)
    cam_uint8   = np.uint8(255 * cam_map)
    cam_resized = cv2.resize(cam_uint8, (224, 224))

    heatmap     = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)   # BGR
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    original_224 = np.uint8(cv2.resize(original_np, (224, 224)))

    # 0.6 original + 0.4 heatmap (matches skinml.py cv2.addWeighted call)
    overlay = cv2.addWeighted(original_224, 0.6, heatmap_rgb, 0.4, 0)

    _, buf = cv2.imencode(".png", overlay)
    return base64.b64encode(buf).decode("utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# POST /predict
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts a skin lesion image and returns:
      - binary_prediction       : 'Benign' | 'Malignant'
      - binary_confidence       : float 0-1  (sigmoid of binary head)
      - multi_class_prediction  : one of 7 class codes
      - multi_class_description : human-readable class name
      - multi_class_confidence  : float 0-1
      - all_class_probabilities : dict of all 7 softmax scores
      - gradcam_image           : base64 PNG of the GradCAM overlay
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image (jpg / png / webp)")

    image_bytes = await file.read()
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not decode image")

    original_np = np.array(image)   # [H, W, 3] uint8 RGB — kept for overlay

    # ── Step 1: Fast inference under no_grad ─────────────────────────────────
    # Use a separate tensor so the no_grad context does not poison the tensor
    # we pass to GradCAM in Step 2.
    with torch.no_grad():
        infer_tensor    = infer_transform(image).unsqueeze(0).to(DEVICE)
        out_multi, out_binary = model(infer_tensor)

        binary_prob = torch.sigmoid(out_binary).item()

        multi_probs = torch.softmax(out_multi, dim=1)
        multi_conf, multi_idx = torch.max(multi_probs, dim=1)

        multi_label       = CLASS_NAMES[multi_idx.item()]
        multi_conf_val    = multi_conf.item()
        class_idx_for_cam = multi_idx.item()

        # Override binary label using the class-based malignancy mapping
        # (more reliable than the raw sigmoid threshold alone)
        binary_label = "Malignant" if multi_label in MALIGNANT_CLASSES else "Benign"
        # binary_prob is still the sigmoid value — use as confidence reference
        binary_conf  = binary_prob if binary_label == "Malignant" else (1.0 - binary_prob)

        all_class_probs = {
            CLASS_NAMES[i]: round(multi_probs[0, i].item(), 4)
            for i in range(len(CLASS_NAMES))
        }

    # ── Step 2: GradCAM with a fresh grad-enabled tensor ─────────────────────
    # grad_cam.generate() calls model.forward() then score.backward(),
    # so autograd must be fully active — do NOT wrap in no_grad.
    gradcam_b64 = None
    try:
        gradcam_tensor = infer_transform(image).unsqueeze(0).to(DEVICE)
        gradcam_tensor.requires_grad_(True)

        cam_map     = grad_cam.generate(gradcam_tensor, class_idx_for_cam)
        gradcam_b64 = build_gradcam_overlay_b64(cam_map, original_np)
        print(f"[INFO] GradCAM OK — class: {CLASS_NAMES[class_idx_for_cam]}")
    except Exception as exc:
        print(f"[ERROR] GradCAM failed: {exc}")
        traceback.print_exc()

    return {
        "binary_prediction":       binary_label,
        "binary_confidence":       round(binary_conf, 4),
        "multi_class_prediction":  multi_label,
        "multi_class_description": CLASS_DESCRIPTIONS.get(multi_label, ""),
        "multi_class_confidence":  round(multi_conf_val, 4),
        "all_class_probabilities": all_class_probs,
        "gradcam_image":           gradcam_b64,   # base64 PNG, None if GradCAM failed
    }


# ─────────────────────────────────────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":  "ok",
        "model":   "SkinCancerHybrid (EfficientNet-B0 + ViT)",
        "device":  str(DEVICE),
        "classes": CLASS_NAMES,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8001)))