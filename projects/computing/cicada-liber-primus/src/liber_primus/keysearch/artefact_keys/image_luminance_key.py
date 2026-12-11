"""Round #549: keys read from the 75 page JPEGs' luminance: 8x8 block DC values (raster order), row means and column
means, mod 29 or by 29 equal-count ranks, forward and reversed. IoC first, on 1,000-value windows: a stream that
would lift LP2's IoC past flat text's is excluded unsearched; the rest go to #006.4's skip beam. Stages: ioc, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.image_luminance_key
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
PAGES = lp.RAW / "cicada3301" / "assets" / "2014" / "liber-primus-complete"
WINDOW = 1000
e4.SPAN = 140_000  # every offset of the longest stream (300 x 450 blocks)


def luminance(path) -> np.ndarray:
    """The decoder's own Y plane; draft mode skips PIL's RGB round trip."""
    im = Image.open(path)
    im.draft("YCbCr", im.size)
    y = np.asarray(im, dtype=np.float64)
    return y if y.ndim == 2 else y[:, :, 0]  # some pages are greyscale JPEGs


def raw_streams(path) -> dict[str, np.ndarray]:
    """DC from decoded pixels: a block's mean is 128 + DC x q0 / 8, so DC = (mean - 128) x 8 / q0."""
    y = luminance(path)
    im = Image.open(path)
    if not isinstance(im, JpegImageFile):
        raise TypeError(f"{path} is not a JPEG")
    q0 = im.quantization[0][0]
    h, w = y.shape[0] // 8 * 8, y.shape[1] // 8 * 8
    blocks = y[:h, :w].reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3))
    return {
        "DC": np.rint((blocks.ravel() - 128) * 8 / q0).astype(np.int64),
        "rows": np.rint(y.mean(axis=1)).astype(np.int64),
        "cols": np.rint(y.mean(axis=0)).astype(np.int64),
    }


def ranks(v: np.ndarray) -> np.ndarray:
    """Return each value replaced by its equal-count rank among 29 bins."""
    order = np.argsort(v, kind="stable")
    out = np.empty(len(v), dtype=np.int64)
    out[order] = np.arange(len(v)) * N // len(v)
    return out


def streams() -> dict[str, np.ndarray]:
    """Return the luminance key streams of every page, kind and mapping."""
    out = {}
    for path in sorted(PAGES.glob("*.jpg")):
        for kind, v in raw_streams(path).items():
            for mapping, k in (("mod", v % N), ("rank", ranks(v))):
                out[f"page {path.stem} {kind} {mapping}"] = k
                out[f"page {path.stem} {kind} {mapping} reversed"] = k[::-1].copy()
    return out


def predicted_ioc(k: np.ndarray, *, u: np.ndarray) -> float:
    """Return the IoC a key stream would give to ciphertext of the solved rune shares."""
    f = np.bincount(k, minlength=N) / len(k)
    c = np.array([sum(u[p] * f[(x - p) % N] for p in range(N)) for x in range(N)])
    return float(N * (c**2).sum())


def window_ioc(k: np.ndarray, *, u: np.ndarray) -> float:
    """Median predicted IoC over 1,000-value windows: a locally constant key leaves plaintext IoC in place."""
    w = min(WINDOW, len(k))
    return float(np.median([predicted_ioc(k[s : s + w], u=u) for s in range(0, len(k) - w + 1, w)]))


def ioc_line(n: int) -> float:
    """Return the 99.9th percentile IoC of uniform random runes at a window length."""
    rng = np.random.default_rng(549)
    sims = [lp.ioc(rng.integers(N, size=n)) for _ in range(10_000)]
    return float(np.quantile(sims, 0.999))


def work(job: tuple[str, np.ndarray]) -> list[tuple]:
    """Search every head and its null with one luminance stream and return the best scores."""
    name, k = job
    out = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c, k, d2.MODEL)
        null, _ = e4.search(cn, k, d2.MODEL)
        out.append((real, null, name, i, desc))
    return out


def main() -> None:
    """Screen the streams by predicted IoC and, at the real stage, search the survivors."""
    stage = os.environ["STAGE"]
    flat = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    u = np.bincount(flat, minlength=N) / len(flat)
    lp2 = np.concatenate([np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED])
    line = ioc_line(WINDOW)
    ks = streams()
    pred = {name: window_ioc(k, u=u) for name, k in ks.items()}
    keep = {name: k for name, k in ks.items() if pred[name] <= line}
    print(f"LP2 IoC {lp.ioc(lp2):.4f}; flat-text line (99.9%, n={WINDOW}) {line:.4f}", flush=True)
    for kind in ("DC mod", "rows mod", "cols mod", "DC rank", "rows rank", "cols rank"):
        vals = [v for n, v in pred.items() if f" {kind}" in n]
        print(
            f"  {kind}: predicted IoC {min(vals):.4f}-{max(vals):.4f}; kept {sum(v <= line for v in vals)} of {len(vals)}"
        )
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    first = [next(n for n in keep if n.endswith(kind)) for kind in ("cols rank", "rows mod reversed")]
    for name, off in zip(first, (1_000, 500), strict=True):
        k = ks[name]
        sc, desc = e4.search(k1.encipher(plain=d2.plain[3][: d2.HEAD], k=k, off=off), k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:26]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("549")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(keep.items()), chunksize=4) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
