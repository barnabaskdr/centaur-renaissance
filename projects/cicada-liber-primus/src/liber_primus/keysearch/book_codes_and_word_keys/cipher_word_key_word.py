"""Round #235: cipher word w keyed by word o + w of a key text, the key word repeated to the cipher word's length and
restarted at each cipher word; the solved pages' words and #008.2's texts at every word offset, a 30-rune prefilter
then a skip beam on 200-rune heads beside permuted copies, with one planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.cipher_word_key_word
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM

PRE, TOP, T = 30, 8, 16
PLAIN_WORDS = lp.plain_segments()
HELD = lp.NGram([[r for w in ws for r in w] for n, ws in enumerate(PLAIN_WORDS) if n != 3])


def layout(words: list[list[int]], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return each of the first n runes' word number and position in its word."""
    wi = [w for w, word in enumerate(words) for _ in word][:n]
    ti = [t for word in words for t in range(len(word))][:n]
    return np.array(wi), np.array(ti)


def texts() -> dict[str, list[list[int]]]:
    """Return the key texts as word lists: the solved pages and #008.2 texts."""
    out = {"solved pages": [w for ws in PLAIN_WORDS for w in ws]}
    return out | {n: [w for w in ws if w] for n, ws in k1.texts().items()}


def cyclic(words: list[list[int]]) -> np.ndarray:
    """Return each key word repeated cyclically to a fixed length."""
    return np.array([[w[t % len(w)] for t in range(T)] for w in words], dtype=np.int64)


def decrypt(c, *, wi, ti, words, off, sign, model):
    """Decrypt a head by skip beam with each cipher word keyed by a key word."""
    beams = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        kw = words[off + int(wi[i])]
        nxt = []
        for sc, extra, p in beams:
            extra = 0 if ti[i] == 0 else extra
            t = int(ti[i]) + extra
            opts = [((ci - sign * kw[t % len(kw)]) % lp.N, extra)]
            if i and ci != c[i - 1]:
                q = (ci - sign * kw[(t + 1) % len(kw)]) % lp.N
                if (q + sign * kw[t % len(kw)]) % lp.N == c[i - 1]:
                    opts.append((q, extra + 1))
            for r, e in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), e, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    sc, _, p = beams[0]
    return sc / len(c), p


def search(c, wi, ti, words, cyc, model) -> tuple[float, str]:
    """Search every word offset and sign with the prefilter and the skip beam."""
    offs = np.arange(len(words) - int(wi[-1]) - 1)
    best = (-99.0, "")
    for sign in (1, -1):
        key = cyc[offs[:, None] + wi[None, :PRE], ti[None, :PRE]]
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * key) % lp.N)
        for off in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c=c, wi=wi, ti=ti, words=words, off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} word offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def encipher(words: list[list[int]], *, key: list[list[int]], off: int) -> list[int]:
    """Encipher words, each keyed by the key word at the offset plus its index."""
    out = []
    for w, word in enumerate(words):
        kw, t = key[off + w], 0
        for pr in word:
            c = (pr + kw[t % len(kw)]) % lp.N
            t += 1
            if out and c == out[-1] and avoid.RNG.random() < 0.81:
                c = (pr + kw[t % len(kw)]) % lp.N
                t += 1
            out.append(c)
    return out


TEXTS = texts()
CYC = {n: cyclic(words=ws) for n, ws in TEXTS.items()}
LAYOUT = {i: layout(words=lp.segments()[i][0], n=d2.HEAD) for i, _, _ in d2.CIPHERS}


def _work(item: tuple[str, int, list[int], list[int]]) -> tuple:
    name, i, c, cn = item
    wi, ti = LAYOUT[i]
    real, desc = search(c=c, wi=wi, ti=ti, words=TEXTS[name], cyc=CYC[name], model=d2.MODEL)
    null, _ = search(c=cn, wi=wi, ti=ti, words=TEXTS[name], cyc=CYC[name], model=d2.MODEL)
    return real, null, name, i, desc


def main() -> None:
    """Run the planted control and the word-keyed search on the heads and copies."""
    print(f"python {sys.version.split()[0]}; texts {len(TEXTS)}; words {sum(map(len, TEXTS.values()))}", flush=True)
    head, n = [], 0
    for w in PLAIN_WORDS[3]:
        if n >= d2.HEAD:
            break
        head.append(w[: d2.HEAD - n])
        n += len(head[-1])
    urizen = TEXTS["Blake, Book of Urizen"]
    c = encipher(words=head, key=urizen, off=500)
    wi, ti = layout(words=head, n=d2.HEAD)
    ctrl = search(c=c, wi=wi, ti=ti, words=urizen, cyc=CYC["Blake, Book of Urizen"], model=HELD)
    print(f"control: {ctrl[0]:.3f} {ctrl[1]}", flush=True)
    jobs = [(name, i, c, cn) for name in TEXTS for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, jobs))
    k1.report(label=f"#235 word-by-word running keys, skip rule ({len(TEXTS)} texts)", rows=rows, ctrl=ctrl[0])


if __name__ == "__main__":
    main()
