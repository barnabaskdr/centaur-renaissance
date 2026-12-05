"""Segment the sky in every fetched landscape with CLIPSeg prompted with "the sky", keeping regions that reach the top
rows, and measure its colour: sky share, median log red-to-green ratio and median HSV saturation over sky pixels.
`sheet SEED` draws the 24-painting mask check without dates or colour values. Refrozen after segformer_sky's void.
Arguments: measure DIR… | sheet SEED"""

import functools
import io
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from probe_common import containers
from scipy import ndimage
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

MODEL = "CIDAS/clipseg-rd64-refined"
PROMPT, CUT = "the sky", 0.4  # text prompt and sigmoid cut-off for a sky pixel
TOP = 20  # a sky region must reach the top 1/TOP of the image rows
OUT = Path("out")
SKY = OUT / "sky2.jsonl"
SHEET_N, MIN_FRAC = 24, 0.05
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


@functools.cache
def _store(folder: Path) -> containers.Store:
    return containers.Store(folder)


def image(p: Path) -> Image.Image:
    """Open an image by its folder path, loose or packed into the folder's shards."""
    return Image.open(io.BytesIO(_store(p.parent).read(p.name)))


def images(dirs: list[str]) -> list[Path]:
    """List every .jpg in each folder, loose or packed, as sorted paths."""
    return sorted(Path(d) / n for d in dirs for n in containers.names(Path(d), "*.jpg"))


def measure() -> None:
    """Write one sky2.jsonl row per image in each DIR."""
    paths = images(sys.argv[2:])
    segment = segmenter()
    with SKY.open("w") as f:
        for i, p in enumerate(paths):
            a, m = segment(p)
            row = {"q": p.stem, "dir": p.parent.name, "frac": round(float(m.mean()), 4)}
            if row["frac"] >= MIN_FRAC:
                px = a[m].astype(float) + 1
                hsv = np.asarray(Image.fromarray(a).convert("HSV"))[m]
                row["lrg"] = round(float(np.median(np.log(px[:, 0] / px[:, 1]))), 5)
                row["sat"] = round(float(np.median(hsv[:, 1])) / 255, 5)
            f.write(json.dumps(row) + "\n")
            if i % 200 == 0:
                print(f"  {i + 1} of {len(paths)}", flush=True)
    print(f"✅ {len(paths)} images into {SKY}")


def segmenter() -> Callable[[Path], tuple[np.ndarray, np.ndarray]]:
    """Load CLIPSeg once and return a function giving an image's RGB array and boolean sky mask."""
    proc = CLIPSegProcessor.from_pretrained(MODEL)
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL).eval().to(DEV)

    def run(p: Path) -> tuple[np.ndarray, np.ndarray]:
        im = image(p).convert("RGB")
        a = np.asarray(im)
        with torch.no_grad():
            logits = model(**proc(text=[PROMPT], images=[im], return_tensors="pt").to(DEV)).logits
        prob = torch.sigmoid(logits).reshape(1, 1, *logits.shape[-2:])
        prob = torch.nn.functional.interpolate(prob, size=a.shape[:2], mode="bilinear")[0, 0].cpu().numpy()
        lab, _ = ndimage.label(prob >= CUT)
        top = np.setdiff1d(np.unique(lab[: max(1, lab.shape[0] // TOP)]), [0])
        return a, np.isin(lab, top)

    return run


def sheet() -> None:
    """Draw SHEET_N paintings with seed SEED and tile them with the sky mask tinted, no dates or values."""
    seed = int(sys.argv[2])
    rows = [json.loads(r) for r in (OUT / "sky.jsonl").read_text().splitlines()]  # every fetched painting
    pick = random.Random(seed).sample(rows, SHEET_N)
    segment = segmenter()
    tiles = []
    for r in pick:
        a, m = segment(Path("dl") / r["dir"] / f"{r['q']}.jpg")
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
    canvas.save(OUT / f"sky2-sheet-{seed}.jpg", quality=85)
    (OUT / f"sky2-sheet-{seed}.json").write_text(json.dumps([r["q"] for r in pick]))
    print(f"✅ {OUT / f'sky2-sheet-{seed}.jpg'}")


if __name__ == "__main__":
    {"measure": measure, "sheet": sheet}[sys.argv[1]]()
