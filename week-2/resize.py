
import cv2
import numpy as np


def resize_image(image, size):
    """Resize image while preserving aspect ratio."""

    height, width = image.shape[:2]

    scale = size / max(height, width)

    new_height = max(1, round(height * scale))
    new_width = max(1, round(width * scale))

    interpolation = (
        cv2.INTER_AREA if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    if image.ndim == 2:
        canvas = np.zeros(
            (size, size),
            dtype=np.uint8
        )
    else:
        canvas = np.zeros(
            (size, size, image.shape[2]),
            dtype=np.uint8
        )

    top = (size - new_height) // 2
    left = (size - new_width) // 2

    canvas[
        top:top + new_height,
        left:left + new_width
    ] = resized

    return canvas


def compare_resolutions(image):
    """Generate two resolution versions."""

    return {
        224: resize_image(image, 224),
        512: resize_image(image, 512)
    }
