"""Round #555: each of 3301's byte files (#006.4) and the held key texts read as one integer, big- or little-endian,
and rewritten in base 29, read from the most or the least significant digit, as a running key. #006.4's prefilter
and skip beam over offsets up to 64 KiB, both signs, on 200-rune heads. Stages: control, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.byte_files_as_integers
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
K = e4.SPAN + 3 * d2.HEAD


def digits(x: int, k: int) -> list[int]:
    """The k base-29 digits of x below 29^k, most significant first, by halving."""
    if k <= 64:
        out = []
        for _ in range(k):
            x, r = divmod(x, N)
            out.append(r)
        return out[::-1]
    h = k // 2
    hi, lo = divmod(x, N**h)
    return digits(hi, k - h) + digits(lo, h)


def radix(b: bytes) -> dict[str, np.ndarray]:
    """Return the base-29 digit streams of a byte string read as big- and little-endian integers."""
    out = {}
    for order in ("big", "little"):
        x = int.from_bytes(b, order)
        d = int(x.bit_length() / math.log2(N)) + 2  # an overestimate; leading zeros are stripped
        k = min(K, d)
        out[f"{order}-endian, least significant first"] = np.array(digits(x % N**k, k)[::-1])
        msd = digits(x // N ** (d - K), K) if d > K else digits(x, d)
        out[f"{order}-endian, most significant first"] = np.array(msd[next(i for i, v in enumerate(msd) if v) :])
    return out


def sources() -> dict[str, bytes]:
    """Return the byte files and key texts to convert, keyed by name."""
    out = dict(e4.byte_files())
    for p in sorted((lp.RAW / "keytexts").iterdir()):
        if p.is_file():
            out[f"keytexts/{p.name}"] = p.read_bytes()
    return out


def convert(job: tuple[str, bytes]) -> dict[str, np.ndarray]:
    """Return the base-29 key streams of one source that are long enough to search."""
    name, b = job
    return {f"{name} {form}": k for form, k in radix(b).items() if len(k) > e4.PRE + d2.HEAD}


def work(job: tuple[str, np.ndarray]) -> list[tuple]:
    """Search every head and its null with the key of one source and return the best scores."""
    name, k = job
    out = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c, k, d2.MODEL)
        null, _ = e4.search(cn, k, d2.MODEL)
        out.append((real, null, name, i, desc))
    return out


def main() -> None:
    """Check the digit conversion, run the control and, at the real stage, the search."""
    stage = os.environ["STAGE"]
    x = int.from_bytes(b"\x01\x02\xff" * 50, "big")
    check = digits(x, 120) == [int(c, 29) for c in np.base_repr(x, 29).lower().zfill(120)][-120:]
    print(f"digit check against numpy base_repr: {check}", flush=True)
    src = sources()
    with ProcessPoolExecutor(max_workers=12) as pool:
        ks = {
            n: k for part in pool.map(convert, sorted(src.items(), key=lambda t: -len(t[1]))) for n, k in part.items()
        }
    print(f"sources {len(src)}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name, off in (
        ("wisdom big-endian, most significant first", 1234),
        ("wisdom little-endian, least significant first", 40),
    ):
        k = ks[name]
        c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=k, off=off)
        sc, desc = e4.search(c, k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:24]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("555")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ks.items())) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
