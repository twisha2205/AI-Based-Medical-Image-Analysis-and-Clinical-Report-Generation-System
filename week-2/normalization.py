
import numpy as np


def pixel_normalization(image):
    """Scale uint8 image values to [0, 1]."""

    image = np.asarray(image, dtype=np.uint8)

    return image.astype(np.float32) / 255.0


def percentile_normalization(
    image,
    lower=0.5,
    upper=99.5
):
    """Apply percentile-based intensity scaling."""

    image = np.asarray(image, dtype=np.float32)

    lo, hi = np.percentile(
        image,
        [lower, upper]
    )

    if hi <= lo:
        return np.zeros_like(image, dtype=np.uint8)

    normalized = (
        (image - lo) * 255.0 / (hi - lo)
    )

    return np.clip(
        normalized, 0, 255
    ).round().astype(np.uint8)
