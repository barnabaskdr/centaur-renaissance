"""Round #258: a fixed-length codebook layer, tested by the excess of m-rune words over the solved text and #239 greedy
texts for m 4-8, and by repeated cipher words per length against length-keeping rune shuffles, with planted
controls.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.fixed_length_codebook
"""

import re
import sys
from collections import Counter

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

SPIKE, REPEAT, SHUFFLES, Z = range(4, 9), range(3, 9), 200, 3.09
CODES, CODE_LEN = 40, 5
Q = 1 - 0.01 / len(REPEAT)


def shares(lengths: list[int]) -> np.ndarray:
    """Return the smoothed word-length shares."""
    h = np.bincount(lengths, minlength=20)[:20].astype(float) + 0.5
    return h / h.sum()


def spike(words: list[tuple[int, ...]], base: np.ndarray) -> dict[int, float]:
    """Return the z of the excess of m-rune words for each m."""
    n = len(words)
    s = np.bincount([len(w) for w in words], minlength=20)[:20] / n
    return {m: float((s[m] - base[m]) / np.sqrt(base[m] * (1 - base[m]) / n)) for m in SPIKE}


def repeats(words: list[tuple[int, ...]]) -> dict[int, int]:
    """Return the repeated cipher words per length."""
    out = {}
    for m in REPEAT:
        ws = [w for w in words if len(w) == m]
        out[m] = len(ws) - len(set(ws))
    return out


def reshuffle(words: list[tuple[int, ...]], *, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """Return the words with runes shuffled and lengths kept."""
    flat = rng.permutation([r for w in words for r in w])
    cuts = np.cumsum([len(w) for w in words])[:-1]
    return [tuple(int(x) for x in w) for w in np.split(flat, cuts)]


def repeat_test(words: list[tuple[int, ...]], *, rng: np.random.Generator) -> dict[int, tuple[int, float, bool]]:
    """Test repeated words per length against length-keeping rune shuffles."""
    real = repeats(words=words)
    null = [repeats(words=reshuffle(words=words, rng=rng)) for _ in range(SHUFFLES)]
    out = {}
    for m in REPEAT:
        line = float(np.quantile([x[m] for x in null], Q))
        out[m] = (real[m], line, real[m] > line)
    return out


def plant(ws: list[str], n: int, restart: bool, rng: np.random.Generator) -> list[tuple[int, ...]]:
    """Return a text with short words replaced by fixed-length codes."""
    picks = [ws[j] for j in rng.integers(len(ws), size=n)]
    short = [w for w, _ in Counter(w for w in ws if len(runes(w)) <= 3).most_common(CODES)]
    code = {w: tuple(int(x) for x in rng.integers(lp.N, size=CODE_LEN)) for w in short}
    out = []
    for w in picks:
        if w in code:
            out.append(code[w] if restart else tuple(int(x) for x in rng.integers(lp.N, size=CODE_LEN)))
        else:
            out.append(tuple(int(x) for x in rng.integers(lp.N, size=len(runes(w)))))
    return out


def main() -> None:
    """Run the spike and repeat tests on the unsolved words with planted controls."""
    rng = np.random.default_rng(258)
    ws = [w for t in k1.raw_texts().values() for w in re.findall(r"[A-Z]+", t.upper())]
    bases = {
        "solved plaintext": shares(lengths=[len(w) for s in lp.plain_segments() for w in s]),
        "texts, greedy digraphs": shares(lengths=[len(runes(w)) for w in ws]),
    }
    words = [tuple(w) for i in lp.UNSOLVED for w in lp.segments()[i][0]]
    print(f"python {sys.version.split()[0]}; unsolved words {len(words)}", flush=True)
    pa = plant(ws=ws, n=len(words), restart=False, rng=rng)
    za = spike(words=pa, base=bases["texts, greedy digraphs"])[CODE_LEN]
    pb = repeat_test(words=plant(ws=ws, n=len(words), restart=True, rng=rng), rng=rng)[CODE_LEN]
    print(
        f"control spike at m 5: z {za:.2f}, passes {za >= Z}; control repeats at 5: {pb[0]} against line {pb[1]:.1f}, "
        f"passes {pb[2]}",
        flush=True,
    )
    spikes = {}
    for name, base in bases.items():
        spikes[name] = spike(words=words, base=base)
        print(f"   spike z, {name}: " + ", ".join(f"m {m} {z:+.2f}" for m, z in spikes[name].items()))
    both = [m for m in SPIKE if all(spikes[b][m] >= Z for b in bases)]
    rt = repeat_test(words=words, rng=rng)
    print("   repeats: " + ", ".join(f"length {m} {r} (line {line:.1f})" for m, (r, line, _) in rt.items()))
    hits = [m for m, (_, _, h) in rt.items() if h]
    print(
        f"#258 codebook: spike on both bases at {both or 'no length'}; repeats above the line at {hits or 'no length'}; "
        f"supported {bool(both or hits)}"
    )


if __name__ == "__main__":
    main()
