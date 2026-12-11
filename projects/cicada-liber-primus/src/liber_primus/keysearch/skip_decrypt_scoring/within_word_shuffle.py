"""Round #267: runes shuffled inside each word before an LP1 key (φ(prime) stream, primers, Atbash shifts), scored by
the share of words whose sorted runes match a dictionary word, with a frequency-only skip beam beside permuted
heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.within_word_shuffle
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM, dshuffle

PRE, TOP, OFFSETS, HEAD, MINLEN, HIT = 40, 8, 15_000, 200, 3, 0.50
PHI = np.array([(p - 1) % lp.N for p in lp.primes(15_600)], dtype=np.int64)
PLAIN = lp.plain_segments()
LU = lp.NGram([[r for w in ws for r in w] for ws in PLAIN]).lu
DICT = {tuple(sorted(w)) for n, ws in enumerate(PLAIN) if n != 3 for w in ws} | {
    tuple(sorted(runes(w))) for t in k1.raw_texts().values() for w in re.findall(r"[A-Z]+", t.upper())
}
DICT = {w for w in DICT if len(w) >= MINLEN}


def head(words: list[list[int]]) -> tuple[list[int], list[int]]:
    """Return the first words covering HEAD runes, flattened, with their lengths."""
    out: list[list[int]] = []
    while sum(map(len, out)) < HEAD and len(out) < len(words):
        out.append(words[len(out)])
    return [r for w in out for r in w], [len(w) for w in out]


def share(p: list[int] | tuple[int, ...] | np.ndarray, lens: list[int]) -> float:
    """Return the share of long-enough words whose sorted runes match a dictionary word."""
    found = total = a = 0
    for n in lens:
        if a + n > len(p):
            break
        if n >= MINLEN:
            total += 1
            found += tuple(sorted(int(x) for x in p[a : a + n])) in DICT
        a += n
    return found / total if total else 0.0


def beams(c: list[int], k: np.ndarray, off: int, sign: int) -> list[tuple[int, ...]]:
    """Return the beam of skip-key plaintexts scored by rune frequency."""
    bs = [(0.0, off, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in bs:
            opts = [((ci - sign * k[j % len(k)]) % lp.N, j + 1)]
            if i and ci != c[i - 1]:
                q = (ci - sign * k[(j + 1) % len(k)]) % lp.N
                if (q + sign * k[j % len(k)]) % lp.N == c[i - 1]:
                    opts.append((q, j + 2))
            nxt += [(sc + float(LU[r]), j2, (*p, int(r))) for r, j2 in opts]
        bs = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return [b[2] for b in bs]


def keyed(c: list[int], lens: list[int], k: np.ndarray, offs: int) -> tuple[float, str]:
    """Return the best dictionary share and description over offsets and both signs for one key."""
    best = (0.0, "")
    win = np.lib.stride_tricks.sliding_window_view(np.resize(k, offs + PRE), PRE)[:offs]
    for sign in (1, -1):
        dec = (np.array(c[:PRE])[None, :] - sign * win) % lp.N
        pre = np.array([share(p=d, lens=lens) for d in dec])
        for off in np.argsort(-pre, kind="stable")[:TOP]:
            for p in beams(c=c, k=k, off=int(off), sign=sign):
                s = share(p=p, lens=lens)
                if s > best[0]:
                    best = (s, f"sign {sign:+d} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def search(c: list[int], lens: list[int]) -> dict[str, tuple[float, str]]:
    """Return the best share per key family: φ(primes), each primer and Atbash."""
    out = {"phi(primes)": keyed(c=c, lens=lens, k=PHI, offs=OFFSETS + 1)}
    for w in k1.PRIMERS:
        k = np.array(runes(w), dtype=np.int64)
        out[f"primer {w}"] = keyed(c=c, lens=lens, k=k, offs=len(k))
    at = max((share(p=[(lp.N - 1 - x - s) % lp.N for x in c], lens=lens), s) for s in range(lp.N))
    out["Atbash"] = (at[0], f"shift {at[1]}")
    return out


def _work(item: tuple[int, list[int], list[int], list[int]]) -> tuple:
    i, c, cn, lens = item
    return i, search(c=c, lens=lens), search(c=cn, lens=lens)


def main() -> None:
    """Plant a word-shuffled control, then search every head and permuted copy over a pool."""
    rng = np.random.default_rng(267)
    pw, plens = head([list(rng.permutation(w)) for w in PLAIN[3]])
    ctrl = keyed(c=k1.encipher(plain=pw, k=PHI, off=7_000), lens=plens, k=PHI, offs=OFFSETS + 1)
    print(f"python {sys.version.split()[0]}; dictionary {len(DICT)}; control {ctrl[0]:.3f} {ctrl[1]}", flush=True)
    segs = lp.segments()
    jobs = []
    for i in lp.UNSOLVED:
        c, lens = head(segs[i][0])
        if len(c) < HEAD:
            continue
        jobs.append((i, c, dshuffle(np.array(c), rng=rng), lens))
    with ProcessPoolExecutor(max_workers=3) as pool:
        res = list(pool.map(_work, jobs))
    rows = [(r[0], rn[0], name, i, r[1]) for i, real, null in res for name, r in real.items() for rn in [null[name]]]
    rmax, nmax = max(r[0] for r in rows), max(r[1] for r in rows)
    hits = [r for r in rows if r[0] >= HIT]
    print(
        f"#267 anagrammed words ({len(rows)} searches): control {ctrl[0]:.3f} (passes {ctrl[0] >= HIT}); "
        f"real max {rmax:.3f}, null max {nmax:.3f}; real hits {len(hits)}, null hits {sum(r[1] >= HIT for r in rows)}; "
        f"hit {ctrl[0] >= HIT and bool(hits) and rmax > nmax}"
    )
    for r in sorted(rows, key=lambda x: -x[0])[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
