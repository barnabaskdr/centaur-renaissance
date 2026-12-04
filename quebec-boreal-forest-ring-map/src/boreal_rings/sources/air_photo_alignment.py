"""Register each old air photo preview to today's Esri imagery: search quarter turns, ±14° and 0.6–1.65× the nominal
scale by normalised cross-correlation of band-passed images (the central lit disc against a 2.5× wider satellite
square), then refine. Writes data/airphoto/align.json for boreal_rings.labelling.air_photo_review_page. Run from the
probe folder as -m boreal_rings.sources.air_photo_alignment"""

import csv
import json
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import match_template
from skimage.transform import rescale, rotate

from boreal_rings.labelling.air_photo_review_page import FRAME_M, SRC, _snapshot

OUT = SRC / "align.json"
REF = SRC / "ref"  # wide satellite squares used only for matching
CROP = 0.30  # template half-side as a share of the photo's short side: the evenly lit middle


def _bp(a: np.ndarray) -> np.ndarray:
    a = ndi.gaussian_filter(a, 1.0) - ndi.gaussian_filter(a, 8.0)
    return a / (a.std() + 1e-9)


def _scores(
    ph: np.ndarray,
    *,
    ref: np.ndarray,
    m: float,
    nominal: float,
    ks: Iterable[int],
    angs: Iterable[float],
    fs: Iterable[float],
) -> list[tuple]:
    out = []
    for k in ks:
        p = np.rot90(ph, -k)
        for ang in angs:
            pr = rotate(p, ang, resize=False, mode="edge")
            h, w = pr.shape
            c = min(h, w) * CROP
            crop = pr[int(h / 2 - c) : int(h / 2 + c), int(w / 2 - c) : int(w / 2 + c)]
            for f in fs:
                t = _bp(rescale(crop, nominal * f / m, anti_aliasing=True))
                if t.shape[0] >= min(ref.shape) - 2:
                    continue
                res = match_template(ref, t)
                i = np.unravel_index(res.argmax(), res.shape)
                out.append((float(res.max()), k, float(ang), float(f), int(i[0]), int(i[1]), t.shape[0]))
    return sorted(out, reverse=True)


def align(row: dict) -> dict:
    """Best quarter turn, angle, scale and ground offset of one frame, with its score and the best other turn's."""
    key, lat, lon, scale = Path(row["file"]).stem, float(row["lat"]), float(row["lon"]), int(row["scale"])
    half_ref = scale * FRAME_M * 1.25
    REF.mkdir(exist_ok=True)
    _snapshot(lat, lon=lon, half=half_ref, out=REF / f"{key}.jpg")
    ref0 = np.asarray(Image.open(REF / f"{key}.jpg"), float)
    ph = np.asarray(Image.open(SRC / row["file"]).convert("L"), float)
    nominal = scale * FRAME_M / max(ph.shape)  # metres per photo pixel if the long side is the 9-inch frame
    m = max(25.0, nominal * 1.3, 2 * half_ref / ref0.shape[0])
    ref = _bp(rescale(ref0, 2 * half_ref / ref0.shape[0] / m, anti_aliasing=True))
    coarse = _scores(
        ph, ref=ref, m=m, nominal=nominal, ks=range(4), angs=range(-14, 15, 2), fs=np.arange(0.6, 1.66, 0.05)
    )
    s, k, ang, f = coarse[0][:4]
    other = max((c[0] for c in coarse if c[1] != k), default=0.0)
    fine = _scores(
        ph,
        ref=ref,
        m=m,
        nominal=nominal,
        ks=[k],
        angs=np.arange(ang - 2, ang + 2.01, 0.5),
        fs=np.arange(f - 0.06, f + 0.061, 0.01),
    )
    s, k, ang, f, r0, c0, n = fine[0]
    east = (c0 + n / 2 - ref.shape[1] / 2) * m  # photo centre, metres east and south of the nominal centre
    south = (r0 + n / 2 - ref.shape[0] / 2) * m
    print(f"{key} score {s:.2f} (other turn {other:.2f}) k {k} ang {ang:+.1f} f {f:.2f}", flush=True)
    return {"key": key, "score": round(s, 3), "other": round(other, 3), "k": k, "ang": ang, "mpp": nominal * f,
            "east": east, "south": south}  # fmt: skip


def main() -> None:
    """Align every frame with a preview, in parallel, and write align.json."""
    rows = [r for r in csv.DictReader(open(SRC / "index.csv")) if r["file"] and r["lat"] and (SRC / r["file"]).exists()]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        res = list(ex.map(align, rows))
    json.dump({r["key"]: r for r in res}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
