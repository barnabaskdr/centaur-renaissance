"""Zero-shot sunset-sky scores for the fetched landscapes with the CLIP model the crop probe already caches.
`score DIR OUT` writes one row per image (Commons file stem, sunset prompt's softmax share) to results/OUT;
`sheet N` draws a stratified, shuffled contact sheet with no dates for the hand check that freezes the cut.
Arguments: score DIR OUT.jsonl | sheet N"""

import json
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from painted_skies.measure.clipseg_sky import image, images

CLIP = "openai/clip-vit-large-patch14"
OUT = Path("out")
SCORES = OUT / "scores.jsonl"
SUNSET = "a landscape painting of a sunset or sunrise, with a glowing orange, red or yellow sky near the horizon"
OTHERS = [
    "a landscape painting in daylight under a blue sky",
    "a landscape painting under a grey overcast or stormy sky",
    "a night scene painted by moonlight",
    "a painting of a forest, interior or close view with little or no sky",
    "a portrait or figure painting",
]
SEED = 20261123


def score() -> None:
    """Write the sunset prompt's softmax share for every image in DIR."""
    model, proc = CLIPModel.from_pretrained(CLIP).eval(), CLIPProcessor.from_pretrained(CLIP)
    texts = [SUNSET, *OTHERS]
    paths = images([sys.argv[2]])
    out = OUT / sys.argv[3]
    with out.open("w") as f, torch.no_grad():
        for i in range(0, len(paths), 16):
            batch = paths[i : i + 16]
            imgs = [image(p).convert("RGB") for p in batch]
            logits = model(**proc(text=texts, images=imgs, return_tensors="pt", padding=True)).logits_per_image
            for p, row in zip(batch, logits.softmax(dim=-1), strict=True):
                f.write(json.dumps({"q": p.stem, "path": str(p), "p": round(float(row[0]), 4)}) + "\n")
    print(f"✅ {len(paths)} scored into {out}")


def sheet() -> None:
    """Draw N images, a third each from high, middle and low scores, shuffled into a numbered contact sheet."""
    n = int(sys.argv[2])
    rows = sorted((json.loads(x) for x in SCORES.read_text().splitlines()), key=lambda r: r["p"])
    rng, third = random.Random(SEED), len(rows) // 3
    pick = []
    for lo, hi in ((0, third), (third, 2 * third), (2 * third, len(rows))):
        pick += rng.sample(rows[lo:hi], n // 3)
    hi_tail = [r for r in rows if r["p"] >= 0.3 and r not in pick]
    pick += rng.sample(hi_tail, min(len(hi_tail), n - len(pick)))
    rng.shuffle(pick)
    side, cols = 220, 8
    canvas = Image.new("RGB", (cols * side, -(-len(pick) // cols) * side), "white")
    for i, r in enumerate(pick):
        im = image(Path(r["path"])).convert("RGB")
        im.thumbnail((side - 6, side - 6))
        canvas.paste(im, ((i % cols) * side + 3, (i // cols) * side + 3))
    canvas.save(OUT / "sheet.jpg", quality=85)
    (OUT / "sheet.json").write_text(json.dumps([{"n": i + 1, **r} for i, r in enumerate(pick)]))
    print(f"✅ {len(pick)} on {OUT / 'sheet.jpg'}, left to right, top to bottom")


if __name__ == "__main__":
    {"score": score, "sheet": sheet}[sys.argv[1]]()
