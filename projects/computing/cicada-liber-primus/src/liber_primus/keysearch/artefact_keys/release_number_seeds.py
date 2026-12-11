"""Round #599: numbers from the 2014 release as seeds: file sizes and CRC-32s of the held stage files and page JPEGs,
gzip header times, and the onion addresses as base-32 integers and strings, through the seeded generators of #324,
#333, #355, #524, #576, E2 and #594 and D2's hash streams, from the stream's start, in #591's full beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.release_number_seeds
"""

import base64
import os
import re
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_era_generators import java_php_generators as r333
from liber_primus.keysearch.prng_era_generators import language_runtime_generators as r524
from liber_primus.keysearch.prng_era_generators import mathematica_seed_random as r576
from liber_primus.keysearch.prng_era_generators import python_seed_streams as r324
from liber_primus.keysearch.prng_era_generators import ruby_random_streams as r355
from liber_primus.keysearch.prng_era_generators.phrase_seeded_generators import search
from liber_primus.keysearch.prng_era_generators.seeded_keys_full_beam import CHUNK
from liber_primus.keysearch.prng_sweeps import classic_generators as r594
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

ASSETS = lp.RAW / "cicada3301" / "assets" / "2014"
PAGES = lp.RAW / "iddqd" / "liber-primus__images--full"
ONIONS = lp.RAW / "cicada3301" / "2014.md"
LENGTH = r324.LENGTH


def files() -> list[Path]:
    """Return the held 2014 stage files (READMEs left out) and the page JPEGs."""
    stage = [p for p in sorted(ASSETS.rglob("*")) if p.is_file() and p.name != "README.md"]
    return stage + sorted(PAGES.glob("*.jpg"))


def numbers() -> tuple[list[int], list[bytes]]:
    """Return the release's integer seeds and its onion addresses as phrases."""
    ints: set[int] = set()
    for p in files():
        b = p.read_bytes()
        ints |= {len(b), zlib.crc32(b)}
        if b[:2] == b"\x1f\x8b" and (mtime := struct.unpack("<I", b[4:8])[0]):
            ints.add(mtime)
    onions = sorted(set(re.findall(r"[a-z2-7]{16}\.onion", ONIONS.read_text(encoding="utf-8"))))
    ints |= {int.from_bytes(base64.b32decode(o[:16].upper()), "big") for o in onions}
    phrases = [f.encode() for o in onions for f in (o, o[:16])]
    return sorted(ints), phrases


def built(ints: list[int], phrases: list[bytes]) -> dict[str, tuple[list[str], np.ndarray]]:
    """Return each source's key names and keys over the release seeds, the earlier rounds' seed lists swapped out."""
    vars(d2)["seeds"] = lambda: list(phrases)
    for m in (r324, r333, r355):
        vars(m)["INTS"] = tuple(ints)
    out = {"#324": r324.keys(), "#333": r333.keys(), "#355": r355.keys(), "#524": r524.keys(), "#576": r576.keys()}
    names, ks = [], []
    for s in ints:
        for name, k in [*e2.keys(seed=s), *r594.keys(seed=s)]:
            names.append(f"{s} {name}")
            ks.append(np.asarray(k[:LENGTH], dtype=np.int64))
    out["E2, #594"] = (names, np.array(ks))
    names, ks = [], []
    for s in [*phrases, *(str(i).encode() for i in ints)]:
        for name, k in d2.keys(s):
            names.append(f"{s.decode()[:30]} {name}")
            ks.append(np.asarray(k[:LENGTH], dtype=np.int64))
    out["D2"] = (names, np.array(ks))
    return out


def _beam(item: tuple[str, int, list[int], list[int], list[str], np.ndarray]) -> tuple[str, int, tuple, tuple]:
    src, i, c, cn, names, ks = item
    return src, i, search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)


def _plant(item: tuple[str, list[str], np.ndarray, int]) -> tuple[str, float]:
    src, names, ks, j = item
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=ks[j], off=0)
    return src, search(c=plant, names=names, ks=ks, model=HELD)[0]


def main() -> None:
    """Build the release-number seeds and search their generator and hash streams in the full beam."""
    t = time.time()
    # #524's .NET 10 build runs on the installed .NET 11; its seeded Random output is unchanged.
    os.environ["DOTNET_ROLL_FORWARD"] = "Major"
    ints, phrases = numbers()
    keys = built(ints=ints, phrases=phrases)
    ok = all(len(ks) and ks.shape[1] >= LENGTH for _, ks in keys.values())
    counts = {s: len(n) for s, (n, _) in keys.items()}
    print(
        f"python {sys.version.split()[0]}; files {len(files())}; ints {len(ints)}; phrases {len(phrases)}", flush=True
    )
    print(f"keys {counts}; full length {ok}", flush=True)
    rng = np.random.default_rng(599)
    plants = [(s, n, ks, int(j)) for s, (n, ks) in keys.items() for j in rng.choice(len(n), size=2, replace=False)]
    jobs = [
        (s, i, list(c), list(cn), n[a : a + CHUNK], ks[a : a + CHUNK])
        for s, (n, ks) in keys.items()
        for i, c, cn in d2.CIPHERS
        for a in range(0, len(n), CHUNK)
    ]
    with ProcessPoolExecutor(max_workers=10) as pool:
        ctrls = list(pool.map(_plant, plants))
        print(f"controls {[(s, round(v, 3)) for s, v in ctrls]}; found {sum(v >= d2.HIT for _, v in ctrls)} of 14")
        if os.environ.get("CONTROLS_ONLY"):
            return
        parts = list(pool.map(_beam, jobs))
    for src, (names, _) in keys.items():
        rows = []
        for i, _, _ in d2.CIPHERS:
            mine = [(r, n) for s, h, r, n in parts if s == src and h == i]
            real, null = max((r for r, _ in mine), key=lambda x: x[0]), max(n[0] for _, n in mine)
            rows.append((real[0], null, src, i, real[1]))
        k1.report(
            label=f"#599 {src} at release seeds ({len(names)} keys)",
            rows=rows,
            ctrl=max(v for s, v in ctrls if s == src),
        )
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
