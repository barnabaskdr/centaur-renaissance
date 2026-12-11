"""Round #240: each unsolved sentence of 60+ runes enciphered with phi(p) of the successive primes from its own start
index 0-9,999; a 30-rune prefilter, then the skip beam over the sentence, beside its difference-permuted copy; ten
planted 80-rune pieces as the control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.sentence_prime_stream_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle
from liber_primus.keysearch.sign_rules.positional_sign_rules import PRIMES
from liber_primus.statistics.prime_numerology.cipher_unit_prime_sums import units

STARTS, PRE, TOP, MIN_LEN, PIECE, PIECES, GATE = 10_000, 30, 8, 60, 80, 10, 8
KEY = [int(x) for x in (PRIMES - 1) % lp.N]
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
WIN = np.lib.stride_tricks.sliding_window_view(np.array(KEY), PRE)[:STARTS]


def search(c: list[int], model: lp.NGram) -> tuple[float, str]:
    """Prefilter the start indices at both signs, then skip-decode the top candidates."""
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * WIN) % lp.N)
        for off in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c, k=KEY, off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} start {int(off)} :: {lp.latin(p[:30])}")
    return best


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    j, c, cn = item
    real, desc = search(c=c, model=d2.MODEL)
    null, _ = search(c=cn, model=d2.MODEL)
    return real, null, f"sentence {j} ({len(c)} runes)", j, desc


def main() -> None:
    """Plant ten controls, then search every sentence and permuted copy over a pool."""
    rng = np.random.default_rng(240)
    sents = [[int(x) for x in u] for u in units(kind="sentences") if len(u) >= MIN_LEN]
    print(f"python {sys.version.split()[0]}; sentences of {MIN_LEN}+ runes {len(sents)}; starts {STARTS}", flush=True)
    found = 0
    for j in range(PIECES):
        piece = PLAIN[3][j * PIECE % (len(PLAIN[3]) - PIECE) :][:PIECE]
        sc = search(c=k1.encipher(plain=piece, k=np.array(KEY), off=int(rng.integers(STARTS))), model=HELD)[0]
        found += sc >= k1.HIT
        print(f"   control piece {j}: {sc:.3f}", flush=True)
    passed = found >= GATE
    print(f"controls reaching the line: {found} of {PIECES}; control passes {passed}", flush=True)
    jobs = [(j, c, dshuffle(np.array(c), rng=rng)) for j, c in enumerate(sents)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, jobs))
    k1.report(
        label=f"#240 phi(prime) per sentence, skip rule ({len(rows)} sentences)",
        rows=rows,
        ctrl=k1.HIT if passed else -99.0,
    )


if __name__ == "__main__":
    main()
