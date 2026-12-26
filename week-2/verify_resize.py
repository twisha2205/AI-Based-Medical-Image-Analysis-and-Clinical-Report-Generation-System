
import cv2
from config import IU_XRAY_DIR, ROCO_DIR
from resize import resize_image

def verify_resize():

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

        if not images:
            print("No images found!")
            continue

        passed = 0
        failed = 0

        for path in images[:5]:

            image = cv2.imread(
                str(path),
                cv2.IMREAD_UNCHANGED
            )

            if image is None:
                print("FAIL: Cannot read", path.name)
                failed += 1
                continue

            height, width = image.shape[:2]

            for size in [224, 512]:

                try:
                    result = resize_image(image, size)

                    assert result.shape[:2] == (size, size)

                    scale = size / max(height, width)

                    expected_h = max(1, round(height * scale))
                    expected_w = max(1, round(width * scale))

                    # Check aspect ratio preservation
                    original_ratio = width / height
                    resized_ratio = expected_w / expected_h

                    assert abs(original_ratio - resized_ratio) < 0.02

                    # Check black padding
                    top = (size - expected_h) // 2
                    bottom = top + expected_h
                    left = (size - expected_w) // 2
                    right = left + expected_w

                    if top > 0:
                        assert (result[:top] == 0).all()

                    if bottom < size:
                        assert (result[bottom:] == 0).all()

                    if left > 0:
                        assert (result[:, :left] == 0).all()

                    if right < size:
                        assert (result[:, right:] == 0).all()

                    print(
                        f"PASS: {path.name} | "
                        f"{size}x{size} | "
                        f"Content: {expected_w}x{expected_h}"
                    )

                    passed += 1

                except Exception as e:
                    print(f"FAIL: {path.name} | {size} | {e}")
                    failed += 1

        print("\nResults:")
        print("Passed:", passed)
        print("Failed:", failed)


if __name__ == "__main__":
    verify_resize()
