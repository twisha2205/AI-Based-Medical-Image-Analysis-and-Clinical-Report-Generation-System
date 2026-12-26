from PIL import Image
from config import IU_XRAY_DIR, ROCO_DIR

def verify_image_loading():
    datasets = {
        "IU X-ray": IU_XRAY_DIR,
        "ROCOv2": ROCO_DIR
    }

    for name, folder in datasets.items():
        images = []

        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            images.extend(folder.rglob(ext))

        print(f"\n{name}")
        print("Total images:", len(images))

        for path in images[:5]:
            try:
                with Image.open(path) as img:
                    img.verify()

                with Image.open(path) as img:
                    print(
                        "PASS:", path.name,
                        "| Format:", img.format,
                        "| Size:", img.size,
                        "| Mode:", img.mode
                    )

            except Exception as e:
                print("FAIL:", path.name, "| Error:", e)


if __name__ == "__main__":
    verify_image_loading()