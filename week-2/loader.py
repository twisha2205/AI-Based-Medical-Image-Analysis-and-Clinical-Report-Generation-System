import cv2
import numpy as np
from PIL import Image, ImageOps

PARAMS = {
    "seed": 42,
    "resolutions": [224, 512],
    "transforms": ["none", "percentile", "clahe"],
    "percentile_limits": [0.5, 99.5],
    "clahe_clip_limit": 1.5,
    "clahe_tile_grid": 8,
    "gray_tolerance": 3.0,
    "normalization": "pixel / 255",
    "resize": "keep aspect ratio, pad with black",
    "orientation": "no flip, crop or rotation (EXIF orientation applied)",
}


def transform(img, name):
    if name == "percentile":
        lo, hi = np.percentile(img, PARAMS["percentile_limits"])
        if hi > lo:
            img = np.clip((img - lo) * 255.0 / (hi - lo), 0, 255).round().astype(np.uint8)
    elif name == "clahe":
        # grayscale images only
        if np.abs(np.diff(img.astype(np.int16), axis=2)).mean() * 2 < PARAMS["gray_tolerance"]:
            tile = PARAMS["clahe_tile_grid"]
            clahe = cv2.createCLAHE(PARAMS["clahe_clip_limit"], (tile, tile))
            gray = clahe.apply(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return img


def load_image(path, size, name="none"):
    with Image.open(path) as im:
        img = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    img = transform(img, name)

    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

    canvas = np.zeros((size, size, 3), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=method)
    return canvas


def normalize(img):
    return img.astype(np.float32) / 255.0
