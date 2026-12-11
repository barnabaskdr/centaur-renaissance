"""Roadmap #015.16: key material the wider record suggests but no track used. The cicada broods' periods and years,
Bitcoin's genesis block (the Twitter handle 1231507051321 read as epoch milliseconds falls on Bitcoin v0.1's release
day, 2009-01-09), and 3301's OpenPGP fingerprint, through round #008's repeating-key, keystream and seed searches.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.wider_record_keys
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

# Fetched from blockstream.info's block-height/0, block and tx hex endpoints on 2026-10-30.
GENESIS = "000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f"
COINBASE = "The Times 03/Jan/2009 Chancellor on brink of second bailout for banks"
GENESIS_TIME, GENESIS_NONCE = 1231006505, 2083236893
FINGERPRINT = "6D854CD7933322A601C3286D181F01E57A35090F"
N = lp.N


def text_key(t: str) -> list[int]:
    """Return the runes of the letters of a text as a key."""
    return [r for w in t.upper().split() for r in runes("".join(ch for ch in w if ch.isalpha()))]


def number_lists() -> dict[str, list[int]]:
    """Return the repeating number-list keys from broods, Bitcoin and the OpenPGP fingerprint."""
    out = {
        "brood periods 13, 17": [13, 17],
        "brood product 221 digits": [2, 2, 1],
        "brood years 2013, 2014 digits": [2, 0, 1, 3, 2, 0, 1, 4],
        "broods II and XXII": [2, 22],
        "genesis hash hex digits": [int(x, 16) for x in GENESIS],
        "genesis hash bytes": list(bytes.fromhex(GENESIS)),
        "genesis hash bytes reversed": list(bytes.fromhex(GENESIS)[::-1]),
        "fingerprint hex digits": [int(x, 16) for x in FINGERPRINT],
        "fingerprint bytes": list(bytes.fromhex(FINGERPRINT)),
        "coinbase text in runes": text_key(COINBASE),
        "coinbase text in runes, values": [lp.primes(N)[r] for r in text_key(COINBASE)],
        "genesis time digits": [int(x) for x in str(GENESIS_TIME)],
        "genesis nonce digits": [int(x) for x in str(GENESIS_NONCE)],
    }
    return {k: [x % N for x in v] for k, v in out.items()}


def streams() -> dict[str, np.ndarray]:
    """Return the prime and phi(prime) key streams from the brood and year indices."""
    primes = np.array(lp.primes(30_000), dtype=np.int64)
    out = {}
    for name, start in (("brood 13", 13), ("brood 17", 17), ("221", 221), ("2013", 2013), ("2014", 2014)):
        out[f"primes from index {name}"] = primes[start : start + 2000] % N
        out[f"phi(prime) from index {name}"] = (primes[start : start + 2000] - 1) % N
    return out


def seeds() -> list[int | bytes]:
    """Return the integer and byte seeds from the broods, Bitcoin and the fingerprint."""
    ints = [
        13,
        17,
        221,
        2013,
        2014,
        GENESIS_TIME,
        GENESIS_NONCE,
        1231507051,
        int(FINGERPRINT, 16),
        int(FINGERPRINT[-8:], 16),
    ]
    raw = [bytes.fromhex(GENESIS), bytes.fromhex(GENESIS)[::-1], GENESIS.encode(), COINBASE.encode()]
    raw += [bytes.fromhex(FINGERPRINT), FINGERPRINT.encode(), b"7A35090F"]
    return ints + raw


def main() -> None:
    """Run the controls, then the repeating-key, keystream and seed searches."""
    nl, ss, sd = number_lists(), streams(), seeds()
    print(f"python {sys.version.split()[0]}; repeating keys {len(nl)}, keystreams {len(ss)}, seeds {len(sd)}")
    ctrl = k1.controls()
    print(f"controls: {ctrl}", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, nl.items()) for r in rs]
        k1.report(label=f"T16 K5 repeating keys ({len(nl)})", rows=rows, ctrl=ctrl["K5"])
        rows = [r for rs in pool.map(k1._work_stream, ss.items()) for r in rs]
        k1.report(label=f"T16 K2 prime streams ({len(ss)})", rows=rows, ctrl=ctrl["K2"])
        rows = [r for rs in pool.map(k1._work_seed, sd) for r in rs]
        k1.report(label=f"T16 K6 seeds ({len(sd)})", rows=rows, ctrl=ctrl["K6"])


if __name__ == "__main__":
    main()
