import os
import gdown
from pathlib import Path
from dotenv import load_dotenv

# Load global .env
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DOWNLOADS = {
    # ───────── CVD ─────────
    BASE_DIR / "trained_model/nhanes_cvd_xgboost_v1.pth":
        os.getenv("CVD_MODEL_DRIVE_ID"),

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