"""Roadmap #071.1: the bytes of every JPEG 3301 published (the Liber Primus pages, the 2014 stage images and the 2012
and 2013 images) as keystreams under the skip rule, by #006.4's search, with the permuted null and #008.2's control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.published_image_bytes
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

ASSETS = lp.RAW / "cicada3301" / "assets"


def streams() -> dict[str, np.ndarray]:
    """Return each image's bytes mod 29 and with bytes of 232 or more rejected."""
    out = {}
    for f in sorted(p for p in ASSETS.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")):
        a = np.frombuffer(f.read_bytes()[: e4.SPAN + 3 * e4.HEAD], dtype=np.uint8).astype(np.int64)
        name = str(f.relative_to(ASSETS))
        out[f"{name} mod"] = a % lp.N
        out[f"{name} reject"] = a[a < 232] % lp.N
    return out


def main() -> None:
    """Run the control, then search every published image byte stream on the heads and nulls."""
    ts = streams()
    print(f"python {sys.version.split()[0]}; images {len(ts) // 2}; streams {len(ts)}")
    ctrl = k1.controls()["K2"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_stream, ts.items(), chunksize=4) for r in rs]
    k1.report(label="BX1 3301's images as keystreams", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
