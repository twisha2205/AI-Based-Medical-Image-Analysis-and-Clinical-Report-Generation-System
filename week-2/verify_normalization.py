
import numpy as np

from config import IU_XRAY_DIR, ROCO_DIR
from loader import load_original
from normalization import (
    pixel_normalization,
    percentile_normalization
)


def verify_normalization():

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
                image = load_original(path)

                print(f"\nImage: {path.name}")
                print("Original shape:", image.shape)

                # Test 1: Pixel normalization
                pixel_result = pixel_normalization(image)

                assert pixel_result.dtype == np.float32
                assert pixel_result.shape == image.shape
                assert np.isfinite(pixel_result).all()
                assert pixel_result.min() >= 0
                assert pixel_result.max() <= 1

                print(
                    "PASS: Pixel normalization |",
                    "Range:",
                    pixel_result.min(),
                    "to",
                    pixel_result.max()
                )

                # Test 2: Percentile normalization
                percentile_result = percentile_normalization(
                    image,
                    lower=0.5,
                    upper=99.5
                )

                assert percentile_result.dtype == np.uint8
                assert percentile_result.shape == image.shape
                assert np.isfinite(percentile_result).all()
                assert percentile_result.min() >= 0
                assert percentile_result.max() <= 255

                print(
                    "PASS: Percentile normalization |",
                    "Range:",
                    percentile_result.min(),
                    "to",
                    percentile_result.max()
                )

                passed += 1

            except Exception as e:
                print("FAIL:", path.name, "|", e)
                failed += 1

        print("\nResults:")
        print("Passed:", passed)
        print("Failed:", failed)


if __name__ == "__main__":
    verify_normalization()
