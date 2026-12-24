import json
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from loader import PARAMS, load_image

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
IU_DIR = HERE.parent / "dataset" / "iu_xray"
ROCO_MANIFEST = HERE.parent / "output-roco" / "manifest_rocov2.csv"
MODALITIES = ["CT", "MRI", "X-ray", "Ultrasound"]
PER_MODALITY = 2


def make_grid(files, out_path):
    cell, head = max(PARAMS["resolutions"]), 30
    cols = [(s, t) for s in PARAMS["resolutions"] for t in PARAMS["transforms"]]
    grid = Image.new("RGB", (cell * len(cols), (cell + head) * len(files)), "white")
    draw = ImageDraw.Draw(grid)

    for row, path in enumerate(files):
        y = row * (cell + head)
        for col, (size, name) in enumerate(cols):
            img = Image.fromarray(load_image(path, size, name))
            grid.paste(img.resize((cell, cell), Image.NEAREST), (col * cell, y + head))
            draw.text((col * cell + 5, y + 8), f"{size}px | {name}", fill="black")

    grid.save(out_path)


OUT.mkdir(exist_ok=True)
samples = {}


def save_grid(label, files):
    if not files:
        print(f"{label}: no images found")
        return
    make_grid(files, OUT / f"grid_{label}.png")
    samples[label] = [p.name for p in files]
    print(f"{label}: saved grid_{label}.png")


iu_files = sorted(p for p in IU_DIR.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
save_grid("iu_xray", random.Random(PARAMS["seed"]).sample(iu_files, min(6, len(iu_files))))

# one ROCOv2 grid per modality, using the Week 1 manifest
manifest = pd.read_csv(ROCO_MANIFEST)
manifest = manifest[manifest["image_exists"]]
for modality in MODALITIES:
    paths = sorted(manifest.loc[manifest["modality"] == modality, "image_path"])
    chosen = random.Random(PARAMS["seed"]).sample(paths, min(PER_MODALITY, len(paths)))
    save_grid(f"roco_{modality}", [Path(p) for p in chosen])

record = {"parameters": PARAMS, "samples": samples}
(OUT / "preprocessing_params.json").write_text(json.dumps(record, indent=2))