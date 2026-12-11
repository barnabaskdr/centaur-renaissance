"""Round #380: a plaintext autokey of tap span s turns a plaintext repeat of length L into a cipher repeat of length L
- s, whatever the taps, so English's repeats at 6 + s predict cipher 6-gram repeats that the unsolved runes lack.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.autokey_repeat_shortening
"""

import sys
from collections import Counter

import numpy as np
from scipy.stats import poisson

from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS

LENGTH, DRAWS = 12_956, 6
TEXT_FILES = ("agrippa.txt", "geb.txt", "liber_aleph.txt", "new_inquisition.txt")
SPANS = (2, 3, 5, 7, 11, 13)
GRAM = 6
SPELLING = "cw"


def repeats(x: list[int] | np.ndarray, *, n: int) -> int:
    """Count the n-grams occurring more than once, by their extra occurrences."""
    c = Counter(tuple(x[i : i + n]) for i in range(len(x) - n + 1))
    return sum(v - 1 for v in c.values())


def autokey(p: list[int], *, taps: tuple[int, ...], rng: np.random.Generator) -> list[int]:
    """c_i = p_i + the tapped plaintext, with a would-be doublet redrawn at 0.81."""
    out: list[int] = []
    for i, x in enumerate(p):
        y = (x + sum(p[i - t] for t in taps if i >= t)) % lp.N
        if out and y == out[-1] and rng.random() < 0.81:
            y = int((y + rng.integers(1, lp.N)) % lp.N)
        out.append(y)
    return out


def main() -> None:
    """Compare the unsolved 6-gram repeats with those predicted for each autokey tap span."""
    rng = np.random.default_rng(380)
    cipher = [lp.IDX[ch] for i in lp.UNSOLVED for ch in TEXTS[i] if ch in lp.IDX]
    pairs = len(cipher) * (len(cipher) - 1) / 2 / lp.N**GRAM
    seen = repeats(cipher, n=GRAM)
    print(
        f"python {sys.version.split()[0]}; cipher {len(cipher)} runes, repeated {GRAM}-grams {seen}, chance {pairs:.2f}",
        flush=True,
    )
    worst = {}
    for name in TEXT_FILES:
        raw = (lp.RAW / "keytexts" / name).read_text(encoding="utf-8", errors="ignore")
        text = [r for w in spell(raw, spelling=SPELLING) for r in w]
        if len(text) <= LENGTH:
            print(f"{name}: {len(text)} runes, too short", flush=True)
            continue
        counts = {s: [] for s in SPANS}
        planted = []
        for _ in range(DRAWS):
            start = int(rng.integers(0, len(text) - LENGTH))
            window = text[start : start + LENGTH]
            for s in SPANS:
                counts[s].append(repeats(window, n=GRAM + s))
            planted.append(repeats(autokey(window, taps=(2, 3, 5, 7, 11, 13), rng=rng), n=GRAM))
        print(
            f"{name}, {len(text)} runes: predicted cipher repeats by span { ({s: float(np.median(v)) for s, v in counts.items()}) }; planted span 13: {sorted(planted)}",
            flush=True,
        )
        for s in SPANS:
            worst[s] = min(worst.get(s, 1e9), float(np.median(counts[s])))
    for s in SPANS:
        p = poisson.cdf(seen, worst[s] + pairs)
        print(f"#380 span {s}: lowest predicted {worst[s]:.1f}; observed {seen}; Poisson p {p:.5f}", flush=True)


if __name__ == "__main__":
    main()
