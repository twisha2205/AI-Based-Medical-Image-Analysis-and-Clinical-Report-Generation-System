
import numpy as np

from config import IU_XRAY_DIR, ROCO_DIR
from loader import load_original, load_grayscale

from augmentation import (
    brightness_adjustment,
    contrast_adjustment,
    clahe_adjustment
)


def verify_augmentation():

    datasets = {
        "IU X-ray": IU_XRAY_DIR,
        "ROCOv2": ROCO_DIR
    }

    extensions = ["*.png", "*.jpg", "*.jpeg"]

    for name, folder in datasets.items():

        images = []

        for ext in extensions:
            images.extend(folder.rglob(ext))

        print(f"\n========== {name} ==========")

        passed = 0
        failed = 0

        for path in images[:5]:

            try:
                original = load_original(path)

                print(f"\nImage: {path.name}")

                # Test 1: Brightness
                bright = brightness_adjustment(
                    original, factor=1.05
                )

                assert bright.shape == original.shape
                assert bright.dtype == np.uint8
                assert bright.min() >= 0
                assert bright.max() <= 255

                print("PASS: Brightness adjustment")

                # Test 2: Contrast
                contrast = contrast_adjustment(
                    original, factor=1.05
                )

                assert contrast.shape == original.shape
                assert contrast.dtype == np.uint8
                assert contrast.min() >= 0
                assert contrast.max() <= 255

                print("PASS: Contrast adjustment")

                # Test 3: CLAHE
                # Use grayscale copy for both datasets
                gray = load_grayscale(path)

                clahe = clahe_adjustment(
                    gray,
                    clip_limit=1.5,
                    tile_grid=8
                )

                assert clahe.shape == gray.shape
                assert clahe.dtype == np.uint8
                assert clahe.min() >= 0
                assert clahe.max() <= 255

                print("PASS: CLAHE adjustment")

                passed += 1

            except Exception as e:
                print("FAIL:", path.name, "|", e)
                failed += 1

        print("\nResults:")
        print("Passed:", passed)
        print("Failed:", failed)


if __name__ == "__main__":
    verify_augmentation()
