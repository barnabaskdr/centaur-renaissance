"""Roadmap #018.2: the prime-sentence gate on real searches. #008.5, #016.3a, #015.21 and #008.2's keys are searched on
each segment head; the best decryption is extended over the segment by the skip beam, and its period-marked
sentences with a prime GP sum are tested against #016.1's chance rate.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.cribs_and_gates.prime_sentence_gate
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binom, spearmanr

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.statistics.prime_numerology import prime_validator_power as u1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

CHANCE = 0.150
ALPHA = 0.001
MIN_SENTENCES = 20


def sentence_lengths(seg: int) -> list[int]:
    """Return the rune count of each period-ended sentence of a segment; the tail after the last period is dropped."""
    text = "".join(p for s, p in t3.pages() if s == seg)
    parts = text.split(".")[:-1]
    return [n for n in (len(t3.runes(x)) for x in parts) if n]


def gate(plain: list[int], lengths: list[int]) -> tuple[int, int, float]:
    """Return (prime sentences, sentences, binomial p against the chance rate)."""
    cuts = np.cumsum(lengths)
    sums = [t3.gsum(list(x)) for x in np.split(np.array(plain[: cuts[-1]]), cuts[:-1])]
    k = sum(u1.is_prime(s) for s in sums)
    return k, len(sums), float(binom.sf(k - 1, len(sums), CHANCE))


FULL = {i: [r for w in lp.segments()[i][0] for r in w] for i, _, _ in d2.CIPHERS}
LENGTHS = {i: sentence_lengths(i) for i in FULL}


def extend(i: int, *, k: list[int], desc: str) -> tuple[int, int, float]:
    """Extend a best head decryption over the whole segment and return its sentence gate counts."""
    m = lp.must(re.search(r"sign ([+-]\d) offset (\d+)", desc))
    _, p = decrypt(FULL[i], k=k, off=int(m.group(2)), sign=int(m.group(1)), model=d2.MODEL)
    return gate(plain=list(p), lengths=LENGTHS[i])


def _work(item: tuple[str, str, list[int]]) -> list[tuple]:
    family, name, k = item
    rows = []
    for i, c, _ in d2.CIPHERS:
        sc, desc = (
            e4.search(c=c, k=np.array(k), model=d2.MODEL)
            if family == "K2"
            else k1.cyclic_search(c, k=k, model=d2.MODEL)
        )
        if desc:
            rows.append((sc, *extend(i=i, k=list(k), desc=desc), family, name, i))
    return rows


def control() -> None:
    """Run the planted ENERGY control through the search and the gate."""
    plain = [r for w in lp.segments()[4][0] for r in w]
    ms = [[r for w in ws for r in w] for n, ws in enumerate(lp.plain_segments()) if n != 3]
    m = lp.NGram(ms)
    kw = k1.keyword_lists()["ENERGY"]
    c = k1.encipher(plain=plain, k=np.array(kw), off=2)
    sc, desc = k1.cyclic_search(c[: k1.HEAD], k=kw, model=m)
    off = lp.must(re.search(r"sign ([+-]\d) offset (\d+)", desc))
    _, p = decrypt(c, k=kw, off=int(off.group(2)), sign=int(off.group(1)), model=m)
    k, n, pv = gate(plain=list(p), lengths=sentence_lengths(4))
    kt, nt, pt = gate(plain=plain, lengths=sentence_lengths(4))
    print(
        f"control: segment 4 under K3 key ENERGY; head score {sc:.3f}; decrypted {k}/{n} prime, p {pv:.2e}, "
        f"passes {n >= MIN_SENTENCES and pv < ALPHA}; true plaintext {kt}/{nt}, p {pt:.2e}"
    )


def main() -> None:
    """Run the control, then the key searches with the gate applied to each best head."""
    print(f"python {sys.version.split()[0]}; gate: ≥ {MIN_SENTENCES} sentences, binomial p < {ALPHA} against {CHANCE}")
    print(f"sentences per segment: {{{', '.join(f'{i}: {len(v)}' for i, v in LENGTHS.items())}}}")
    control()
    items = [("K5", n, k) for n, k in k1.number_lists().items()]
    items += [("U3a", n, k) for n, k in u1.line_keys(t21.square()).items()]
    items += [("T21", n, k) for n, k in t21.keys(t21.square()).items()]
    items += [("K2", n, list(k)) for n, k in k1.text_streams().items()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, items, chunksize=4) for r in rs]
    eligible = [r for r in rows if r[2] >= MIN_SENTENCES]
    passes = [r for r in eligible if r[3] < ALPHA]
    rho = spearmanr([r[0] for r in rows], [r[1] / r[2] for r in rows])
    print(
        f"W2: searches {len(rows)} ({len(eligible)} on segments with ≥ {MIN_SENTENCES} sentences); passes {len(passes)} "
        f"(expected {ALPHA * len(eligible):.1f}); Spearman trigram score against prime share {rho.statistic:+.3f} "
        f"(p {rho.pvalue:.3f})"
    )
    for fam in ("K5", "U3a", "T21", "K2"):
        fr = [r for r in rows if r[4] == fam]
        print(f"   {fam}: {len(fr)} searches, mean prime share {np.mean([r[1] / r[2] for r in fr]):.3f}")
    print("   best five by trigram score, with their gate:")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"      {r[0]:.3f} {r[4]} {r[5]} | segment {r[6]}: {r[1]}/{r[2]} prime, p {r[3]:.3f}")
    print("   best five by gate p:")
    for r in sorted(rows, key=lambda r: r[3])[:5]:
        print(f"      p {r[3]:.4f} {r[1]}/{r[2]} {r[4]} {r[5]} | segment {r[6]}: trigram {r[0]:.3f}")
    for r in passes:
        print(f"   PASS {r}")


if __name__ == "__main__":
    main()
