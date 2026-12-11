"""Round #545: the 2012-2013 puzzles' numbers (phones, GPS, onion offsets and names, picture names, 509 x 503 x 3301)
as starting points of the prime streams, seeds of #006.2's era generators, and #004.2 and #540 hash seeds. #004.2's
skip beam, model, null and hit line on 200-rune heads. Stages: control, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.puzzle_numbers
"""

import base64
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.doublet_rules import hash_null_runes as r540
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
KLEN = d2.OFFSETS + 2 * d2.HEAD + 8
NTH_LIMIT = 10_000_000
# 2012.md and 2013.md in refdata's cicada3301 notes; coordinates are written as there.
PHONES = (
    "2143909608",
    "2053963301",
    "6265861033",
    "9282373301",
    "7194283301",
    "2536551033",
    "4249991033",
    "4692511033",
)
SMALL = (509, 503, 845145127, 1853143003544, 33091839349, 13, 17)
PICTURES = (162667212858, 414974253863, 598852142735, 876873892385, 935691396441)
PICTURES += (316744223127, 427566844663, 644169769482, 889296759263, 963846244281)
ACCESS = (3789, 1032, 1311, 7167, 4347, 1723, 2911)
OFFSETS = (16433, 33461, 378610, 1111111, 13831, 77977, 12821, 617)
GPS = """52.216802,21.018334 48.85057059876962,2.406892329454422 48.85030144151387,2.407538741827011
47.664196,-122.313301 47.637520,-122.346277 47.622993,-122.312576 37.577070,126.813122 37.5196666666667,126.995
36.0665472222222,-94.1726416666667 33.966808,-117.650488 29.909098706850486,-89.99312818050384 25.684702,-80.441289
21.584069,-158.104211 -33.90281,151.18421 33.092817,-96.08265 26.41968,127.73254 55.793765,37.578608
34.7477910,-92.2690863 38.977845,-76.486451 45.50092,-122.652512 32.478944,-84.983674"""
ONIONS = """4l6uipnstbggwjyv auqgnxjtvdbll3pv avowyfgl5lkzfj3n cginiziglyaobyph cu343l33nqaekrnw emiwp4muu2ktwknf
erwfcsdvx6pm2rsk fv7lyucmeozzd5j4 gbyh7znm6c7ezsmr ky2khlqdf7qdznac p7amjopgric7dfdi pklmx2eeh6fjt7zf q4utgdi2n4m4uim5
qw7mhchzvuq6f2mf sq6wmgv2zcsrix6t ut3qtzbrvs7dtvzp wzwmcwmsk5cb7gjn xsxnaksict6egxkq y2wyuvrqraowagc5"""


def numbers() -> dict[str, int]:
    """Return the puzzle numbers (phones, GPS, offsets, picture names) keyed by label."""
    out = {f"phone {p}": int(p) for p in PHONES} | {f"phone 1{p}": int("1" + p) for p in PHONES}
    out |= {f"number {n}": n for n in (*SMALL, *PICTURES, *ACCESS, *OFFSETS)}
    for pair in GPS.split():
        lat, lon = pair.split(",")
        for tag, s in (("lat", lat), ("lon", lon), ("pair", lat + lon)):
            out[f"gps {tag} {s if tag != 'pair' else pair}"] = int(re.sub(r"\D", "", s))
    for o in ONIONS.split():
        out[f"onion {o}"] = int.from_bytes(base64.b32decode(o.upper()))
    return out


def is_prime(n: int) -> bool:
    """Miller-Rabin on the first 13 prime bases, deterministic below 3.3e24 (onion names are 80-bit)."""
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    if n < 2:
        return False
    if n in bases:
        return True
    if any(n % b == 0 for b in bases):
        return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def primes_from(n: int) -> list[int]:
    """Return the first KLEN primes at or above n."""
    out, x = [], max(n, 2)
    while len(out) < KLEN:
        if is_prime(x):
            out.append(x)
        x += 1
    return out


def small_primes() -> np.ndarray:
    """Return the sieved primes below 190 million as an array."""
    top = 190_000_000  # above the 10^7th prime plus KLEN
    sieve = np.ones(top, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(top**0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = False
    return np.flatnonzero(sieve)


def prime_keys(n: int, *, nth: list[int] | None) -> list[tuple[str, list[int]]]:
    """Return the phi(p) and p keys from the first prime at or above n and from the n-th prime."""
    runs = [("from first prime >= n", primes_from(n))] + ([("from the n-th prime", nth)] if nth else [])
    return [(f"{f} {start}", [(p - d) % N for p in ps]) for start, ps in runs for f, d in (("phi(p)", 1), ("p", 0))]


def work(job: tuple[str, int, list[int] | None]) -> list[tuple]:
    """Search every head and its null with the keys seeded by one puzzle number."""
    name, n, nth = job
    keys = prime_keys(n, nth=nth) + list(e2.keys(seed=n)) + list(d2.keys(str(n).encode()))
    out = []
    for kname, k in keys:
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, name, kname, i, desc))
    for kname, k in r540.streams(str(n).encode()):
        for i, c, cn in d2.CIPHERS:
            sc, desc = r540.best_over(c, k=k, model=d2.MODEL)
            scn, _ = r540.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, name, f"null-key {kname}", i, desc))
    return out


def control() -> None:
    """Plant two heads keyed from known seeds and check the search recovers them."""
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    plants = {
        "perl srand(2143909608)": dict(e2.keys(seed=2143909608))["perl int(rand(29))"],
        "phi(p) from first prime >= 845145127": prime_keys(845145127, nth=None)[0][1],
    }
    for name, k in plants.items():
        c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(k), off=5)
        sc, desc = d2.best_over(c, k=k, model=held)
        print(f"control {name} at offset 5: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True)
    r540.control()


def main() -> None:
    """Build the number list and prime table, run the control and, at the real stage, the search."""
    stage = os.environ["STAGE"]
    nums, table = numbers(), small_primes()
    jobs = [(k, n, table[n - 1 : n - 1 + KLEN].tolist() if 1 <= n <= NTH_LIMIT else None) for k, n in nums.items()]
    print(f"numbers {len(nums)}; nth-prime starts {sum(j[2] is not None for j in jobs)}", flush=True)
    control()
    if stage != "real":
        return
    rules_clean("545")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, jobs) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"decodes {len(rows)} real, {len(rows)} null; hit at {d2.HIT}", flush=True)
    print(f"real max {real.max():.3f}, null max {null.max():.3f}, real hits {(real >= d2.HIT).sum()}", flush=True)
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} seg {r[4]} {r[2]} {r[3]} {r[5]}", flush=True)


if __name__ == "__main__":
    main()
