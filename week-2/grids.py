
import random
import cv2
import matplotlib.pyplot as plt

from config import (
    IU_XRAY_DIR,
    ROCO_DIR,
    GRID_DIR,
    RESOLUTIONS,
    RANDOM_SEED,
    SUPPORTED_FORMATS
)

from loader import load_original
from resize import resize_image
from normalization import percentile_normalization
from augmentation import clahe_adjustment


def convert_to_grayscale(image):

    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )


def generate_grid(image_path, dataset_name):

    original = load_original(image_path)

    # STEP 1: Apply transformations BEFORE resizing

    percentile = percentile_normalization(
        original,
        lower=0.5,
        upper=99.5
    )

    gray = convert_to_grayscale(original)

    clahe = clahe_adjustment(
        gray,
        clip_limit=1.5,
        tile_grid=8
    )

    # STEP 2: Resize each version and add padding

    images = []
    titles = []

    for size in RESOLUTIONS:

        original_resized = resize_image(
            original, size
        )

        percentile_resized = resize_image(
            percentile, size
        )

        clahe_resized = resize_image(
            clahe, size
        )

        images.extend([
            original_resized,
            percentile_resized,
            clahe_resized
        ])

        titles.extend([
            f"{size} x {size} - Original",
            f"{size} - Percentile",
            f"{size} - CLAHE"
        ])

    # STEP 3: Generate comparison grid

    fig, axes = plt.subplots(
        2, 3,
        figsize=(13, 9)
    )

    for ax, image, title in zip(
        axes.flat, images, titles
    ):

        if image.ndim == 2:
            ax.imshow(image, cmap="gray")
        else:
            ax.imshow(image)

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"{dataset_name}: {image_path.name}"
    )

    plt.tight_layout()

    output_path = (
        GRID_DIR /
        f"{dataset_name}_{image_path.stem}_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


def process_dataset(folder, dataset_name):

    print(f"\n========== {dataset_name} ==========")

    files = sorted(
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    )

    print("Total images:", len(files))

    if not files:
        print("No images found.")
        return

    rng = random.Random(RANDOM_SEED)

    selected = rng.sample(
        files,
        min(6, len(files))
    )

    for path in selected:

        try:
            generate_grid(path, dataset_name)

        except Exception as e:
            print("ERROR:", path.name, "|", e)


def main():

    GRID_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    process_dataset(
        IU_XRAY_DIR,
        "IU_XRAY"
    )

    process_dataset(
        ROCO_DIR,
        "ROCOv2"
    )

    print("\nGrid generation completed.")


if __name__ == "__main__":
    main()
