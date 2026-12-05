"""Agreement test, frozen in probe.md before it runs: does clipseg_sky.py's sky log R/G rank Zerefos et al. 2007's
Table B1 paintings as their own R/G does? Tate's matched works, resized to 500 px width, segmented by its CLIPSeg.
Arguments: fetch MATCH_CSV DL_DIR | test MATCH_CSV DL_DIR"""

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from painted_skies.measure.clipseg_sky import MIN_FRAC, OUT, segmenter

WIDTH = 500  # sky2's Commons thumbnail width
MIN_N, ALPHA, PERMS, SEED = 30, 0.05, 10000, 20261124
ROWS = OUT / "zerefos_sky.jsonl"


def rows(match: Path) -> list[dict[str, str]]:
    """Table B1 rows matched to one Tate accession number."""
    return [r for r in csv.DictReader(match.open()) if r["acc"]]


def present(match: Path, *, dl: Path) -> list[dict[str, str]]:
    """Matched rows whose image was fetched; Tate's image host lacks some works."""
    return [r for r in rows(match) if (dl / f"{r['acc']}.jpg").exists()]


def fetch(match: Path, dl: Path) -> None:
    """Download each matched work's large Tate image and save it 500 px wide."""
    dl.mkdir(parents=True, exist_ok=True)
    for r in rows(match):
        out = dl / f"{r['acc']}.jpg"
        if out.exists():
            continue
        a = r["acc"]
        url = f"https://media.tate.org.uk/art/images/work/{a[0]}/{a[:3]}/{a}_10.jpg"
        got = subprocess.run(["curl", "-sfL", "--retry", "3", url], capture_output=True, check=False)
        if got.returncode:
            print(f"  {a}: no image ({got.returncode})")
            continue
        body = got.stdout
        im = Image.open(io.BytesIO(body)).convert("RGB")
        im.resize((WIDTH, round(im.height * WIDTH / im.width))).save(out, quality=95)
    print(f"✅ {len(list(dl.glob('*.jpg')))} images in {dl}")


def test(match: Path, dl: Path) -> None:
    """Measure each image's sky and print Spearman's rho with Zerefos's R/G and its one-sided permutation p."""
    segment = segmenter()
    pairs = []
    with ROWS.open("w") as f:
        for r in present(match=match, dl=dl):
            a, m = segment(dl / f"{r['acc']}.jpg")
            row = {"acc": r["acc"], "rg": float(r["rg"]), "frac": round(float(m.mean()), 4)}
            if row["frac"] >= MIN_FRAC:
                px = a[m].astype(float) + 1
                row["lrg"] = round(float(np.median(np.log(px[:, 0] / px[:, 1]))), 5)
                pairs.append((row["lrg"], np.log(row["rg"])))
            f.write(json.dumps(row) + "\n")
    head = f"matched {len(rows(match))}, fetched {len(present(match=match, dl=dl))}, with a sky {len(pairs)}"
    x, y = np.array(pairs).T if pairs else (np.array([]), np.array([]))
    if len(x) < MIN_N:
        print(f"{head}: VOID (under {MIN_N})")
        return
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(SEED)
    null = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(PERMS)])
    p = float((null >= rho).mean())
    print(f"{head}; Spearman rho {rho:+.3f}, one-sided p {p:.4f} -> "
          f"{'AGREES' if rho > 0 and p < ALPHA else 'DOES NOT AGREE'}")  # fmt: skip


if __name__ == "__main__":
    {"fetch": fetch, "test": test}[sys.argv[1]](match=Path(sys.argv[2]), dl=Path(sys.argv[3]))
