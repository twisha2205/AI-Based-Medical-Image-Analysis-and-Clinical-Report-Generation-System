
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

IU_XRAY_DIR = PROJECT_DIR / "dataset" / "iu_xray"/"images"
ROCO_DIR= PROJECT_DIR/ "dataset" / "roco"/"IMG"
OUTPUT_DIR = BASE_DIR / "output"
GRID_DIR = OUTPUT_DIR / "comparison_grids"

RESOLUTIONS = [224, 512]

TRANSFORMS = ["none", "percentile", "clahe"]

PERCENTILE_LIMITS = [0.5, 99.5]

CLAHE_CLIP_LIMIT = 1.5
CLAHE_TILE_GRID = 8

RANDOM_SEED = 42

SUPPORTED_FORMATS = {
    ".png", ".jpg", ".jpeg",
    ".bmp", ".tif", ".tiff"
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRID_DIR.mkdir(parents=True, exist_ok=True)

print("IU X-ray exists:", IU_XRAY_DIR.exists())
print("ROCOv2 exists:", ROCO_DIR.exists())
