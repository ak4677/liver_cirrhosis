
import pickle
import torch
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any
import uvicorn


import subprocess, sys, os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(BASE_DIR, "trained_model", "nhanes_cvd_xgboost_v1.pth")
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
# -----------------------------
# Utility: Load torch checkpoint
# -----------------------------
def load_checkpoint(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


# -----------------------------
# Feature Engineering (Copied & Minimal)
# -----------------------------
REFUSAL_CODES = {
    7: np.nan, 9: np.nan, 77: np.nan, 99: np.nan,
    777: np.nan, 999: np.nan, 7777: np.nan, 9999: np.nan,
}

BINARY_COLS = [
    "Gender", "Hypertension_Dx", "BP_Medication", "Diabetes_Dx",
    "Smoked_100_Cigarettes", "Vigorous_Work_Activity",
    "Vigorous_Rec_Activity", "Sleep_Trouble",
]


def build_features(df: pd.DataFrame, feature_dict, retained_columns):
    x = df.copy()
    x.rename(columns=feature_dict, inplace=True)

    # Derived features
    if "Systolic_BP_1" in x.columns and "Systolic_BP_2" in x.columns:
        x["Mean_Systolic_BP"] = x[["Systolic_BP_1", "Systolic_BP_2"]].mean(axis=1)

    if "Diastolic_BP_1" in x.columns and "Diastolic_BP_2" in x.columns:
        x["Mean_Diastolic_BP"] = x[["Diastolic_BP_1", "Diastolic_BP_2"]].mean(axis=1)

    if "Mean_Systolic_BP" in x.columns and "Mean_Diastolic_BP" in x.columns:
        x["Pulse_Pressure"] = x["Mean_Systolic_BP"] - x["Mean_Diastolic_BP"]

    if "Age" in x.columns:
        x["Age_Group"] = pd.cut(
            x["Age"], bins=[0, 40, 55, 65, 200], labels=[0, 1, 2, 3]
        ).astype(float)

    if "BMI" in x.columns:
        x["BMI_Category"] = pd.cut(
            x["BMI"], bins=[0, 18.5, 25, 30, 200], labels=[0, 1, 2, 3]
        ).astype(float)

    if "Hypertension_Dx" in x.columns and "Diabetes_Dx" in x.columns:
        x["HT_DM_Combined"] = (
            (x["Hypertension_Dx"] == 1).astype(int)
            + (x["Diabetes_Dx"] == 1).astype(int)
        )

    # Binary mapping
    for col in BINARY_COLS:
        if col in x.columns:
            x[col] = x[col].map({1: 1, 2: 0})

    # Replace refusal codes
    for col in x.columns:
        x[col] = x[col].replace(REFUSAL_CODES)

    # Ensure same columns
    for col in retained_columns:
        if col not in x.columns:
            x[col] = np.nan

    return x[retained_columns]


# -----------------------------
# Predictor Class
# -----------------------------
class Predictor:
    def __init__(self, model_path: str):
        checkpoint = load_checkpoint(model_path)

        self.model = pickle.loads(checkpoint["model_bytes"])
        self.imputer = pickle.loads(checkpoint["imputer"])
        self.feature_names = checkpoint["feature_names"]
        self.retained_columns = checkpoint["retained_columns"]
        self.feature_dict = checkpoint["feature_dict"]

    def predict(self, patient_dict: Dict[str, Any]):
        raw_df = pd.DataFrame([patient_dict])

        features = build_features(
            raw_df,
            self.feature_dict,
            self.retained_columns
        )

        x = features[self.feature_names]

        x_imputed = pd.DataFrame(
            self.imputer.transform(x),
            columns=self.feature_names
        )

        prob = float(self.model.predict_proba(x_imputed)[0, 1])

        if prob < 0.20:
            risk = "Low"
        elif prob < 0.40:
            risk = "Moderate"
        elif prob < 0.65:
            risk = "High"
        else:
            risk = "Very High"

        return {
            "cvd_risk_score": round(prob, 4),
            "cvd_positive": prob >= 0.5,
            "risk_level": risk
        }


# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI()

predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        predictor = Predictor(MODEL_PATH)
    return predictor

class InputData(BaseModel):
    data: Dict[str, Any]


@app.get("/")
def root():
    return {"message": "CVD Prediction API running on port 8003"}


@app.post("/predict")
def predict(data: InputData):
    model = get_predictor()
    result = model.predict(data.data)
    return {"result": result}


# -----------------------------
# Run Server
# -----------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8003)))

