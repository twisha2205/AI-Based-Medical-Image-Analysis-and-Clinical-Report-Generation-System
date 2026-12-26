
import json
from datetime import datetime

from config import (
    RESOLUTIONS,
    RANDOM_SEED,
    GRID_DIR,
    OUTPUT_DIR,
    IU_XRAY_DIR,
    ROCO_DIR
)

from grids import main as generate_grids
from verification import main as run_verification


def save_parameters():

    parameters = {
        "task": "Week 02 - Medical Image Preprocessing",

        "datasets": {
            "IU_XRAY": str(IU_XRAY_DIR),
            "ROCOv2": str(ROCO_DIR)
        },

        "resolutions": RESOLUTIONS,

        "random_seed": RANDOM_SEED,

        "preprocessing_order": [
            "Load original image",
            "Apply intensity transformations",
            "Resize while preserving aspect ratio",
            "Add black padding",
            "Pixel normalization when preparing model input"
        ],

        "normalization": {
            "pixel_normalization": "pixel / 255",
            "output_range": "[0, 1]",
            "data_type": "float32",
            "percentile_limits": [0.5, 99.5]
        },

        "augmentation": {
            "brightness_factor": 1.05,
            "contrast_factor": 1.05,
            "clahe_clip_limit": 1.5,
            "clahe_tile_grid": [8, 8]
        },

        "resize": {
            "method": "Aspect ratio preservation",
            "padding": "Black padding",
            "interpolation_downscaling": "INTER_AREA",
            "interpolation_upscaling": "INTER_LINEAR"
        },

        "orientation": {
            "exif_orientation": "Applied when available",
            "flip": False,
            "crop": False,
            "rotation": False
        },

        "generated_on": datetime.now().isoformat()
    }

    output_file = OUTPUT_DIR / "preprocessing_params.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(parameters, file, indent=4)

    print("\nPreprocessing parameters saved:", output_file)


def main():

    print("=" * 50)
    print("WEEK 02 - IMAGE PREPROCESSING PIPELINE")
    print("=" * 50)

    # Create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GRID_DIR.mkdir(parents=True, exist_ok=True)

    # Check dataset paths
    print("\nDataset availability:")

    print("IU X-ray:", IU_XRAY_DIR.exists())
    print("ROCOv2:", ROCO_DIR.exists())

    if not IU_XRAY_DIR.exists() or not ROCO_DIR.exists():
        raise FileNotFoundError(
            "One or both dataset directories could not be found."
        )

    # Step 1: Generate comparison grids
    print("\nSTEP 1: GENERATING COMPARISON GRIDS")
    print("-" * 50)

    generate_grids()

    # Step 2: Run verification
    print("\nSTEP 2: RUNNING VERIFICATION")
    print("-" * 50)

    run_verification()

    # Step 3: Save parameters
    print("\nSTEP 3: SAVING PREPROCESSING PARAMETERS")
    print("-" * 50)

    save_parameters()

    print("\n" + "=" * 50)
    print("WEEK 02 PIPELINE COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()
