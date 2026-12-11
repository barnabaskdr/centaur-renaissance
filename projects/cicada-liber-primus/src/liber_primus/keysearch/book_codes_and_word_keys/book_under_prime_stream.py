"""Round #470: a stacked key, c = p + b_t + q_(s+t), a book from its start under φ(p_n) or p_n entered at s. Skips move
both together. A full skip beam runs at every entry, since #442's window prefilter lost 9 of 30 plants here.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.book_under_prime_stream
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

STREAMS = {"phi(p_n)": (P - 1) % lp.N, "p_n": P % lp.N}


def books() -> dict[str, np.ndarray]:
    """Return the rune streams of the books long enough to serve as keys."""
    out = {n.removesuffix(" :: rune"): k[:NEED] for n, k in k1.text_streams().items() if n.endswith(" :: rune")}
    return {n: k for n, k in out.items() if "reversed" not in n and len(k) == NEED}


def search(c: list[int], book: np.ndarray, q: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Search every entry point and sign of the prime stream under a book with the skip beam."""
    best = (-99.0, "")
    for sign in (1, -1):
        for s in range(OFFSETS):
            sc, p = decrypt(c, k=(book + q[s : s + NEED]) % lp.N, off=0, sign=sign, model=model)
            if sc > best[0]:
                best = (float(sc), f"sign {sign:+d}, entry {s} :: {lp.latin(list(p)[:30])}")
    return best


def _work(item: tuple) -> tuple:
    i, c, cn, title, book, name = item
    real, null = search(c, book, STREAMS[name], d2.MODEL), search(cn, book, STREAMS[name], d2.MODEL)
    return real[0], null[0], f"{title[:24]} + {name}", i, real[1]


def _control(item: tuple) -> float:
    c, book, name = item
    return search(c, book, STREAMS[name], HELD)[0]


def main() -> None:
    """Print each book spectral overlap with solved text, run the controls and search the heads."""
    bs, rng = books(), np.random.default_rng(470)
    plain = [r for s in lp.plain_segments() for w in s for r in w]
    f = np.fft.fft(np.bincount(plain, minlength=lp.N) / len(plain))
    for title, b in bs.items():
        g = np.fft.fft(np.bincount(b, minlength=lp.N) / len(b))
        h = np.fft.fft(np.bincount(STREAMS["phi(p_n)"], minlength=lp.N) / len(P))
        print(f"{title[:30]}: predicted ioc {1 + float((abs(f[1:] * g[1:] * h[1:]) ** 2).sum()):.5f}")
    jobs = []
    names = list(bs)
    for _ in range(30):
        title, name = names[int(rng.integers(len(names)))], list(STREAMS)[int(rng.integers(2))]
        s, t = int(rng.integers(OFFSETS)), int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
        c = k1.encipher(plain=PLAIN[3][t : t + d2.HEAD], k=(bs[title] + STREAMS[name][s : s + NEED]) % lp.N, off=0)
        jobs.append((c, bs[title], name))
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_control, jobs))
        print(f"books {len(bs)}; controls {sorted(round(r, 3) for r in runs)}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        work = [(i, c, cn, t, b, n) for i, c, cn in d2.CIPHERS for t, b in bs.items() for n in STREAMS]
        rows = list(pool.map(_work, work))
    k1.report(label=f"#470 book under prime stream ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
