
import cv2
import numpy as np


def brightness_adjustment(image, factor=1.05):

    result = image.astype(np.float32) * factor

    return np.clip(
        result, 0, 255
    ).round().astype(np.uint8)


def contrast_adjustment(image, factor=1.05):

    mean = image.mean()

    result = (
        (image.astype(np.float32) - mean)
        * factor + mean
    )

    return np.clip(
        result, 0, 255
    ).round().astype(np.uint8)


def clahe_adjustment(
    image,
    clip_limit=1.5,
    tile_grid=8
):
    """Apply CLAHE to grayscale images."""

    if image.ndim != 2:
        raise ValueError(
            "CLAHE requires a grayscale image."
        )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid, tile_grid)
    )

    return clahe.apply(image)
