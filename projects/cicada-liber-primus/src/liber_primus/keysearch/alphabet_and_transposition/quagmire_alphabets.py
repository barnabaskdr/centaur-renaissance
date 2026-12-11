"""Round #294: Quagmire-style keyword-mixed rune alphabets (plain side, cipher side, both, or the key through it) over
the φ(prime) stream at offsets to 4,999, a 30-rune prefilter then #286's skip beam over 29 × 29 tables.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.quagmire_alphabets
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers.cycle_walking_prime_values import decrypt
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

PRE, TOP, OFFSETS = 30, 8, 5000
PHI = np.array([(p - 1) % lp.N for p in lp.primes(OFFSETS + 2 * d2.HEAD + 400)], dtype=np.int64)
KEYWORDS = ("DIVINITY", "CIRCUMFERENCE", "FIRFUMFERENFE", "PRIMES")
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def mixed(word: str) -> np.ndarray:
    """Return the rune alphabet with the keyword runes first and the others in order."""
    head = list(dict.fromkeys(runes(word)))
    return np.array(head + [r for r in range(lp.N) if r not in head])


def tables(word: str, form: str, sign: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the encipher and decipher tables of a Quagmire form for a keyword and sign."""
    s = mixed(word)
    inv = np.argsort(s)
    k, p = np.arange(lp.N)[:, None], np.arange(lp.N)[None, :]
    enc = {
        "I": s[p] + sign * k,
        "II": s[(p + sign * k) % lp.N],
        "III": s[(inv[p] + sign * k) % lp.N],
        "key": p + sign * s[k],
    }[form] % lp.N
    return enc, np.argsort(enc, axis=1)


def search(c: list[int], model: lp.NGram, only: tuple[str, str, int] | None = None) -> dict[str, tuple[float, str]]:
    """Search every keyword, form and sign over the phi(prime) offsets with the skip beam."""
    out = {}
    win = np.lib.stride_tricks.sliding_window_view(PHI[: OFFSETS + PRE - 1], PRE)
    for word in KEYWORDS:
        for form in ("I", "II", "III", "key"):
            for sign in (1, -1):
                if only and only != (word, form, sign):
                    continue
                enc, dec = tables(word=word, form=form, sign=sign)
                pre = model.score_batch(dec[win, np.array(c[:PRE])[None, :]])
                best = (-99.0, "")
                for j in np.argpartition(-pre, TOP)[:TOP]:
                    sc, p = decrypt(c=c, s=PHI[int(j) :], enc=enc, dec=dec, model=model)
                    if sc > best[0]:
                        best = (sc, f"offset {int(j)} :: {lp.latin(p[:30])}")
                out[f"{word} {form}, sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted control and the Quagmire alphabet search on the heads and copies."""
    enc, _ = tables(word="DIVINITY", form="III", sign=1)
    s, out, j = PHI[2500:], [], 0
    for pr in PLAIN[3][: d2.HEAD]:
        c = int(enc[s[j], pr])
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = int(enc[s[j], pr])
            j += 1
        out.append(c)
    ctrl = search(c=out, model=HELD, only=("DIVINITY", "III", 1))["DIVINITY III, sign +1"][0]
    print(f"python {sys.version.split()[0]}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]
    k1.report(
        label=f"#294 keyword-mixed alphabets over φ(prime), skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl
    )


if __name__ == "__main__":
    main()
