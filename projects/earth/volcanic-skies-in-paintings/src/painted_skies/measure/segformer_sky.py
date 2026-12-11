"""Segment the sky in every fetched landscape with SegFormer's ADE20K sky class and measure its colour: the share of
the image that is sky, the median log red-to-green ratio and the median HSV saturation over sky pixels. `sheet` draws
the 24-painting mask check, shown without dates or colour values.
Arguments: measure DIR… | sheet"""

import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from painted_skies.measure.clipseg_sky import image, images

MODEL = "nvidia/segformer-b2-finetuned-ade-512-512"
OUT = Path("out")
SKY = OUT / "sky.jsonl"
SHEET_N, SEED, MIN_FRAC = 24, 20261124, 0.05
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def measure() -> None:
    """Write one sky.jsonl row per image in each DIR."""
    paths = images(sys.argv[2:])
    segment = segmenter()
    with SKY.open("w") as f:
        for i in range(0, len(paths), 8):
            batch = paths[i : i + 8]
            imgs, ms = segment(batch)
            for p, a, m in zip(batch, imgs, ms, strict=True):
                row = {"q": p.stem, "dir": p.parent.name, "frac": round(float(m.mean()), 4)}
                if row["frac"] >= MIN_FRAC:
                    px = a[m].astype(float) + 1
                    hsv = np.asarray(Image.fromarray(a).convert("HSV"))[m]
                    row["lrg"] = round(float(np.median(np.log(px[:, 0] / px[:, 1]))), 5)
                    row["sat"] = round(float(np.median(hsv[:, 1])) / 255, 5)
                f.write(json.dumps(row) + "\n")
            if i % 400 == 0:
                print(f"  {i + len(batch)} of {len(paths)}", flush=True)
    print(f"✅ {len(paths)} images into {SKY}")


def segmenter() -> Callable[[list[Path]], tuple[list[np.ndarray], list[np.ndarray]]]:
    """Load SegFormer once and return a function giving each image's RGB array and boolean sky mask."""
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval().to(DEV)
    sky = next(i for i, name in model.config.id2label.items() if name == "sky")

    def run(paths: list[Path]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        imgs = [np.asarray(image(p).convert("RGB")) for p in paths]
        with torch.no_grad():
            logits = model(**proc(images=imgs, return_tensors="pt").to(DEV)).logits.cpu()
        out = []
        for a, lg in zip(imgs, logits, strict=True):
            up = torch.nn.functional.interpolate(lg[None], size=a.shape[:2], mode="bilinear", align_corners=False)
            out.append(up[0].argmax(dim=0).numpy() == sky)
        return imgs, out

    return run


def sheet() -> None:
    """Draw SHEET_N measured paintings at random and tile them with the sky mask tinted, no dates or values."""
    rows = [json.loads(r) for r in SKY.read_text().splitlines()]
    pick = random.Random(SEED).sample(rows, SHEET_N)
    paths = [Path("dl") / r["dir"] / f"{r['q']}.jpg" for r in pick]
    imgs, ms = segmenter()(paths)
    tiles = []
    for a, m in zip(imgs, ms, strict=True):
        b = a.copy()
        b[m] = (0.5 * b[m] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
        pair = Image.new("RGB", (512, 256))
        for k, x in enumerate((a, b)):
            im = Image.fromarray(x)
            im.thumbnail((256, 256))
            pair.paste(im, (256 * k, 0))
        tiles.append(pair)
    canvas = Image.new("RGB", (512 * 4, 256 * 6), "white")
    for k, t in enumerate(tiles):
        canvas.paste(t, (512 * (k % 4), 256 * (k // 4)))
        ImageDraw.Draw(canvas).text((512 * (k % 4) + 4, 256 * (k // 4) + 4), str(k + 1), fill="red")
    canvas.save(OUT / "sky-sheet.jpg", quality=85)
    (OUT / "sky-sheet.json").write_text(json.dumps([r["q"] for r in pick]))
    print(f"✅ {OUT / 'sky-sheet.jpg'}")


if __name__ == "__main__":
    {"measure": measure, "sheet": sheet}[sys.argv[1]]()
