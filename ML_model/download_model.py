import os
import gdown
from pathlib import Path
from dotenv import load_dotenv

# Load global .env
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DOWNLOADS = {
    # ───────── SKIN ─────────
    BASE_DIR / "skin_cancer/best_skin_cancer_model.pth":
        os.getenv("SKIN_MODEL_DRIVE_ID"),

    # ───────── LIVER ─────────
    BASE_DIR / "liver_cirrhosis/liver_outputs/liver_tabnet.pth":
        os.getenv("LIVER_TABNET_DRIVE_ID"),

    BASE_DIR / "liver_cirrhosis/liver_outputs/ensemble_backup.pkl":
        os.getenv("LIVER_ENSEMBLE_DRIVE_ID"),

    BASE_DIR / "liver_cirrhosis/liver_outputs/knn_imputer.pkl":
        os.getenv("LIVER_IMPUTER_DRIVE_ID"),

    BASE_DIR / "liver_cirrhosis/liver_outputs/robust_scaler.pkl":
        os.getenv("LIVER_SCALER_DRIVE_ID"),

    BASE_DIR / "liver_cirrhosis/liver_outputs/calibrator.pkl":
        os.getenv("LIVER_CALIBRATOR_DRIVE_ID"),

    BASE_DIR / "liver_cirrhosis/liver_outputs/shap_explainer.pkl":
        os.getenv("LIVER_SHAP_DRIVE_ID"),

    BASE_DIR / "liver_cirrhosis/liver_outputs/feature_config.json":
        os.getenv("LIVER_FEAT_CONFIG_DRIVE_ID"),

    BASE_DIR / "liver_cirrhosis/liver_outputs/threshold.json":
        os.getenv("LIVER_THRESHOLD_DRIVE_ID"),

    BASE_DIR/ "liver_cirrhosis/liver_outputs/liver_tabnet_state.pth":
        os.getenv("LIVER_TABNET_STATE_DRIVE_ID"),

    # ───────── CVD ─────────
    BASE_DIR / "cvd/trained_model/nhanes_cvd_xgboost_v1.pth":
        os.getenv("CVD_MODEL_DRIVE_ID"),


    # ───────── BASIC HEALTH ─────────
    BASE_DIR / "basic_health/trained_models/health_moe_full.pth":
        os.getenv("BASIC_MOE_DRIVE_ID"),
}


def download_if_missing(local_path: Path, drive_id: str):
    if not drive_id:
        return

    if local_path.exists():
        print(f"✓ Exists: {local_path}")
        return

    local_path.parent.mkdir(parents=True, exist_ok=True)

    url = f"https://drive.google.com/uc?id={drive_id}"
    print(f"⬇ Downloading {local_path.name}...")

    gdown.download(url, str(local_path), quiet=False)

    print(f"✓ Downloaded: {local_path}")


if __name__ == "__main__":
    print("🚀 Starting model downloads...\n")

    for path, drive_id in DOWNLOADS.items():
        download_if_missing(path, drive_id)

    print("\n✅ All models ready.")