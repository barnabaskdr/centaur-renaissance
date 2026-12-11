"""Roadmap #004.2: hash-derived keystreams under the skip-on-doublet rule. Key bytes come from H(H(...H(seed))) or
H(seed || i), taken mod 29 or rejecting bytes >= 232; b_skipdec's width-4 beam decrypts each segment's first 200
runes at chain offsets 0-31. A hit scores >= -4.50 per rune.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.shared_engines.hash_derived_keys
"""

import hashlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.book_number_keys import hex2014
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

HEAD = 200
OFFSETS = 32
HIT = -4.50
HASHES = ("md5", "sha1", "sha256", "sha512", "sha3_512", "blake2b")
TEXT = lp.RAW / "iddqd" / "liber-primus__translation"


def seeds():
    """Return the set of candidate seed strings and byte values."""
    out = {
        "3301",
        "1033",
        "cicada",
        "Cicada",
        "cicada3301",
        "Cicada 3301",
        "liber primus",
        "Liber Primus",
        "LiberPrimus",
        "instar",
        "emergence",
        "parable",
        "divinity",
        "DIVINITY",
        "FIRFUMFERENFE",
        "circumference",
    }
    hexes = set()
    for f in sorted(TEXT.glob("*.txt")):
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = re.sub(r"\s+", " ", ln.split("\t")[-1]).strip()
            if ln and not ln.startswith("+") and re.search(r"[A-Za-z]", ln):
                out |= {ln, ln.lower(), ln.replace(" ", "")}
            hexes |= set(re.findall(r"[0-9a-f]{128}", ln))
    hexes |= {h.hex() for h in hex2014()}
    return sorted(s.encode() for s in out) + sorted(
        hexes_b for h in hexes for hexes_b in (h.encode(), bytes.fromhex(h))
    )


def stream(seed, algo, mode, nbytes):
    """Return nbytes of hash output, chained or counter-mode, from the seed."""
    out, h, i = b"", seed, 0
    while len(out) < nbytes:
        h = hashlib.new(algo, h if mode == "chain" else seed + str(i).encode()).digest()
        out += h
        i += 1
    return out


def keys(seed):
    """Yield each hash and mode's key stream mod 29 and with bytes at or above 232 rejected."""
    for algo in HASHES:
        for mode in ("chain", "counter"):
            raw = stream(seed, algo, mode, 4 * (HEAD + OFFSETS) + 64)
            yield f"{algo} {mode} mod", [b % lp.N for b in raw]
            yield f"{algo} {mode} reject", [b % lp.N for b in raw if b < 232]


def best_over(c, *, k, model):
    """Return the best score and description over both signs and all chain offsets."""
    best = (-99.0, "")
    for sign in (1, -1):
        for off in range(OFFSETS):
            kk = k[off : off + 2 * HEAD + 8]
            sc, p = decrypt(c, k=kk, off=0, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {off} :: {lp.latin(p[:30])}")
    return best


def work(seed):
    """Score every key stream of one seed against each segment and its permuted copy."""
    out = []
    for name, k in keys(seed):
        for i, c, cn in CIPHERS:
            sc, desc = best_over(c, k=k, model=MODEL)
            scn, _ = best_over(cn, k=k, model=MODEL)
            out.append((sc, scn, seed[:40], name, i, desc))
    return out


plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
MODEL = lp.NGram(plain)
_segs = lp.segments()
_rng = np.random.default_rng(seed=3301)
CIPHERS = []
for _i in lp.UNSOLVED:
    _c = [r for w in _segs[_i][0] for r in w][:HEAD]
    if len(_c) == HEAD:
        CIPHERS.append((_i, _c, dshuffle(np.array(_c), rng=_rng)))


def main():
    """Run the planted skip-rule control, then search every seed over the process pool."""
    sd = seeds()
    print(
        f"python {sys.version.split()[0]}; seeds {len(sd)}; hashes {len(HASHES)} x chain/counter x mod/reject; "
        f"segments {len(CIPHERS)}; offsets {OFFSETS}; signs 2; hit at >= {HIT}"
    )

    # Planted control: segment 4 (index 3 of plain_segments) under SHA-256 chain of a phrase, offset 5, skip rate 0.81.
    ctrl_model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = dict(keys(b"A WARNING"))["sha256 chain reject"]
    out, j = [], 5
    for pr in plain[3][:HEAD]:
        c = (pr + k[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + k[j]) % lp.N
            j += 1
        out.append(c)
    sc, desc = best_over(out, k=k, model=ctrl_model)
    print(f"control: planted at offset 5 -> {sc:.3f} ({desc[:22]}); reaches the hit line: {sc >= HIT}")

    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, sd, chunksize=4) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"decryptions scored: {len(rows)} real, {len(rows)} null (each the best over offsets and signs)")
    print(
        f"real: max {real.max():.3f}, 99.9th pct {np.percentile(real, 99.9):.3f}; null: max {null.max():.3f}, "
        f"99.9th pct {np.percentile(null, 99.9):.3f}; real hits {int((real >= HIT).sum())}, null hits "
        f"{int((null >= HIT).sum())}"
    )
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) seed {r[2]!r} {r[3]} segment {r[4]} {r[5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
