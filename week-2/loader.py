
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def load_original(image_path):
    """
    Load an image while preserving its grayscale or RGB format.
    Apply EXIF orientation correction.
    Return a NumPy array.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    try:
        with Image.open(image_path) as img:

            # Correct orientation using EXIF metadata
            img = ImageOps.exif_transpose(img)

            # Preserve grayscale images
            if img.mode in ["1", "L"]:
                img = img.convert("L")

            # Convert colour images to RGB
            else:
                img = img.convert("RGB")

            image = np.array(img)

        if image.dtype != np.uint8:
            raise ValueError(
                f"Unsupported image data type: {image.dtype}"
            )

        return image

    except Exception as e:
        raise RuntimeError(
            f"Unable to load image {image_path}: {e}"
        )


def load_grayscale(image_path):
    """Load an image as grayscale."""

    image = load_original(image_path)

    if image.ndim == 2:
        return image

    return np.array(
        Image.fromarray(image).convert("L")
    )


def load_rgb(image_path):
    """Load an image as RGB."""

    image = load_original(image_path)

    if image.ndim == 2:
        return np.array(
            Image.fromarray(image).convert("RGB")
        )

    return image
