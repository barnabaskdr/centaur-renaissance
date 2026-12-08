"""Measure the horizon band of each painting's sky at full resolution: Commons landscapes at 1280 px, Tate oil paintings
1700-1900 and the Zerefos-matched works at Tate's largest size. Images are streamed, measured and dropped, resumably.
The band is, per image column, the lowest BAND share of that column's CLIPSeg sky pixels: the sky nearest the skyline.
Arguments: commons | tate"""

import csv
import hashlib
import io
import json
import subprocess
import sys
import time
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

from painted_skies.harvest.fetch import UA
from painted_skies.measure.clipseg_sky import CUT, DEV, MIN_FRAC, MODEL, PROMPT, TOP

WIDTH = 1280  # a standard Commons thumbnail step; Commons throttles non-standard widths harder
BAND = 0.25  # share of each column's sky pixels, from the skyline up, counted as horizon
MIN_COL = 4  # sky pixels a column needs to give a band
GAP_S = 0.1
FIRST, LAST = 1700, 1900  # Tate sample years
OUT = Path("out")
TATE_CSV = OUT / "zerefos" / "tate" / "artwork_data.csv"
MATCH = OUT / "zerefos" / "tate_match.csv"


def commons_url(name: str) -> str:
    """Return a Commons file's WIDTH px thumbnail URL from the upload host's md5-sharded path."""
    f = name.replace(" ", "_")
    h = hashlib.md5(f.encode()).hexdigest()
    q = urllib.parse.quote(f)
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{h[0]}/{h[:2]}/{q}/{WIDTH}px-{q}"


def tate_url(acc: str) -> str:
    """Return a Tate work's largest public image URL."""
    return f"https://media.tate.org.uk/art/images/work/{acc[0]}/{acc[:3]}/{acc}_10.jpg"


def commons() -> Iterator[tuple[str, str]]:
    """Yield (Wikidata id, image URL) for every listed Commons landscape."""
    for f in sorted(Path("dl/data").glob("landscapes-*.csv")):
        for r in csv.DictReader(f.open()):
            name = urllib.parse.unquote(r["img"].rsplit("/", 1)[1])
            yield r["p"].rsplit("/", 1)[1], commons_url(name=name)


def tate() -> Iterator[tuple[str, str]]:
    """Yield (accession, image URL) for every Tate oil painting FIRST-LAST and every Zerefos-matched work."""
    with TATE_CSV.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    accs = [
        r["accession_number"]
        for r in rows
        if r["medium"].lower().startswith("oil paint") and r["year"].isdigit() and FIRST <= int(r["year"]) <= LAST
    ]
    accs += [r["acc"] for r in csv.DictReader(MATCH.open()) if r["acc"]]
    for a in dict.fromkeys(accs):
        yield a, tate_url(acc=a)


def get(url: str) -> bytes | None:
    """Fetch a URL through curl, backing off on HTTP 429; None when the host has no image."""
    wait = 60.0
    for _ in range(4):
        r = subprocess.run(
            ["curl", "-sL", "-A", UA["User-Agent"], "-w", "%{http_code}", "-o", "-", url],
            capture_output=True,
            check=True,
        )
        body, code = r.stdout[:-3], int(r.stdout[-3:])
        if code == 200:
            return body
        if code != 429:
            return None
        print(f"  429, waiting {wait:.0f} s", flush=True)
        time.sleep(wait)
        wait *= 2
    raise RuntimeError(f"still rate-limited: {url}")


def band(m: np.ndarray) -> np.ndarray:
    """Return the horizon-band mask: per column, the lowest BAND share of its sky pixels."""
    out = np.zeros_like(m)
    for c in np.flatnonzero(m.sum(axis=0) >= MIN_COL):
        rows = np.flatnonzero(m[:, c])
        out[rows[-max(1, round(BAND * len(rows))) :], c] = True
    return out


def lrg(a: np.ndarray, *, m: np.ndarray) -> float:
    """Return the median log red-to-green ratio over the masked pixels."""
    px = a[m].astype(float) + 1
    return round(float(np.median(np.log(px[:, 0] / px[:, 1]))), 5)


def main(source: str) -> None:
    """Append one row per painting of SOURCE to out/horizon-SOURCE.jsonl, skipping ones already measured."""
    path = OUT / f"horizon-{source}.jsonl"
    done = {json.loads(r)["q"] for r in path.read_text().splitlines()} if path.exists() else set()
    todo = [(q, u) for q, u in {"commons": commons, "tate": tate}[source]() if q not in done]
    print(f"{len(done)} measured, {len(todo)} to go", flush=True)
    proc = CLIPSegProcessor.from_pretrained(MODEL)
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL).eval().to(DEV)
    with path.open("a") as f:
        for i, (q, url) in enumerate(todo):
            body = get(url=url)
            time.sleep(GAP_S)
            if body is None:
                f.write(json.dumps({"q": q, "missing": True}) + "\n")
                continue
            im = Image.open(io.BytesIO(body)).convert("RGB")
            a = np.asarray(im)
            with torch.no_grad():
                logits = model(**proc(text=[PROMPT], images=[im], return_tensors="pt").to(DEV)).logits
            prob = torch.sigmoid(logits).reshape(1, 1, *logits.shape[-2:])
            prob = torch.nn.functional.interpolate(prob, size=a.shape[:2], mode="bilinear")[0, 0].cpu().numpy()
            lab, _ = ndimage.label(prob >= CUT)
            m = np.isin(lab, np.setdiff1d(np.unique(lab[: max(1, lab.shape[0] // TOP)]), [0]))
            row = {"q": q, "w": a.shape[1], "frac": round(float(m.mean()), 4)}
            if row["frac"] >= MIN_FRAC:
                row["lrg"], row["hlrg"] = lrg(a=a, m=m), lrg(a=a, m=band(m=m))
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"  {i + 1} of {len(todo)}", flush=True)
    print(f"✅ {source} into {path}")


if __name__ == "__main__":
    main(source=sys.argv[1])
