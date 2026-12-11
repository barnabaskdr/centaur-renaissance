"""Round #424: an all-or-nothing package per segment: a trailer of 8-32 runes minus a hash of the body gives K, which
seeds a hash stream or an offset into φ(p_n) or p_n; the skip beam reads the body's head, against permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.all_or_nothing_package
"""

import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.hash_and_cipher_keys.previous_unit_hash import HEAD, runes
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS

TRAILERS = range(8, 33)
BYTES = 320
FORMS = ("runes", "latin", "indices")
USES = ("chain mod", "chain reject", "counter mod", "counter reject", "phi(p_n) offset", "p_n offset")


def seed(body: list[int], form: str) -> bytes:
    """Return the body as the seed bytes in the given form: runes, Latin or raw indices."""
    if form == "runes":
        return "".join(lp.RUNES[x] for x in body).encode()
    return lp.latin(body).encode() if form == "latin" else bytes(body)


def stream(k: list[int], algo: str, use: str) -> np.ndarray:
    """The key K names: a hash stream seeded by its index bytes, or K in base 29 as an offset under 5,000."""
    if "offset" in use:
        at = sum(x * 29**n for n, x in enumerate(k)) % OFFSETS
        return (P[at : at + NEED] - ("phi" in use)) % lp.N
    mode, read = use.split()
    raw = d2.stream(bytes(k), algo, mode, BYTES)
    return np.array([b % lp.N for b in raw if read == "mod" or b < 232], dtype=np.int64)


def digest(body: list[int], form: str, algo: str, t: int) -> list[int]:
    """Return the hash of the body reduced mod 29 to the trailer length."""
    return [b % lp.N for b in d2.stream(seed(body, form), algo, "counter", t)[:t]]


def search(c: list[int], t: int, model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Return the best score and decrypt per trailer form, hash and use of the recovered key."""
    body, tail, out = c[:-t], np.array(c[-t:]), {}
    for form, algo, ks in itertools.product(FORMS, d2.HASHES, (1, -1)):
        k = ((tail - ks * np.array(digest(body, form, algo, t))) % lp.N).tolist()
        for use, sign in itertools.product(USES, (1, -1)):
            sc, p = decrypt(body[:HEAD], k=stream(k, algo, use), off=0, sign=sign, model=model)
            out[f"t {t} {form} {algo} K {ks:+d} {use} sign {sign:+d}"] = (float(sc), lp.latin(list(p)[:30]))
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, t = item
    real, null = search(c, t, d2.MODEL), search(cn, t, d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def plant(s: int, t: int, form: str, algo: str, use: str, rng: np.random.Generator) -> list[int]:
    """Build a body and trailer package whose key unlocks planted text."""
    k = rng.integers(0, lp.N, t).tolist()
    body = [*k1.encipher(plain=PLAIN[3][s : s + HEAD], k=stream(k, algo, use), off=0), 1, 2, 3]
    return body + ((np.array(k) + digest(body, form, algo, t)) % lp.N).tolist()


def main() -> None:
    """Run the planted packages, then every segment and trailer length with permuted copies."""
    rng = np.random.default_rng(424)
    heads = []
    for i, c, _ in d2.CIPHERS:
        full = runes(TEXTS[i])
        if not (full[:HEAD] == list(c) and len(full) >= HEAD + max(TRAILERS)):
            raise ValueError("failed check: full[:HEAD] == list(c) and len(full) >= HEAD + max(TRAILERS)")
        heads.append((i, full, dshuffle(np.array(full), rng=rng)))
    print(f"python {sys.version.split()[0]}; heads {[len(f) for _, f, _ in heads]}", flush=True)
    best = -99.0
    for form, algo, use in (
        ("runes", "sha256", "counter mod"),
        ("latin", "md5", "chain reject"),
        ("indices", "sha1", "p_n offset"),
    ):
        t0, runs = time.perf_counter(), []
        for _ in range(10):
            s, t = int(rng.integers(0, len(PLAIN[3]) - HEAD)), int(rng.integers(8, 33))
            res = search(plant(s, t, form, algo, use, rng), t, HELD)
            runs.append(res[f"t {t} {form} {algo} K +1 {use} sign +1"][0])
        best = max(best, *runs)
        print(
            f"controls {form} {algo} {use}: {sorted(round(r, 3) for r in runs)}; {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    if os.environ.get("CONTROLS_ONLY"):
        return
    items = [(i, c, cn, t) for i, c, cn in heads for t in TRAILERS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#424 all-or-nothing package ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
