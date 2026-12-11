"""Round #300: mean length of the first word after a segment start or `.,;:` minus that of other words, on segments
7–15 with a unit bootstrap, against the solved segments and eight rune-spelt prose texts split at the same marks.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.unit_start_word_length
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

MARKS, REPS = r"[.,;:]", 10_000
PROSE = (
    "Blake, Marriage of Heaven and Hell + Song of Liberty",
    "Crowley, Liber AL",
    "Mumonkan (Senzaki and Reps)",
    "Emerson, Self-Reliance",
    "Guest, Mabinogion",
    "Matthew (KJV)",
    "Jung, Red Book draft (csrkd)",
    "2013 KOAN",
)
TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]


def rune_units(i: int) -> list[list[int]]:
    """Return the word lengths of a segment split into punctuation units."""
    out = []
    for u in re.split(MARKS, TEXTS[i].replace("/", "")):
        ws = [sum(c in lp.IDX for c in w) for w in re.split(r"[-&%§\"]+", u)]
        if ws := [n for n in ws if n]:
            out.append(ws)
    return out


def latin_units(text: str) -> list[list[int]]:
    """Return the rune word lengths of a Latin text split into punctuation units."""
    out = []
    for u in re.split(MARKS, text):
        if ws := [len(runes(w)) for w in re.findall(r"[A-Z]+", u.upper())]:
            out.append(ws)
    return out


def d(units: list[list[int]]) -> float:
    """Return the mean first-word length minus that of other words."""
    first = [u[0] for u in units]
    rest = [n for u in units for n in u[1:]]
    return float(np.mean(first) - np.mean(rest))


def main() -> None:
    """Bootstrap the unit-start word-length excess against solved segments and prose texts."""
    rng = np.random.default_rng(300)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    du = d(units=real)
    boot = [d(units=[real[j] for j in rng.integers(0, len(real), len(real))]) for _ in range(REPS)]
    lo, hi = np.quantile(boot, [0.005, 0.995])
    refs = {"solved Liber Primus": d(units=[u for i in lp.SOLVED_PLAIN for u in rune_units(i=i)])}
    raw = k1.raw_texts()
    refs |= {name: d(units=latin_units(text=raw[name])) for name in PROSE}
    rmin, rmax = min(refs.values()), max(refs.values())
    print(f"python {sys.version.split()[0]}; unsolved units {len(real)}")
    for name, v in refs.items():
        print(f"   reference {v:+.3f} {name}")
    print(f"#300 unsolved D {du:+.3f}, 99% interval {lo:+.3f} to {hi:+.3f}; reference {rmin:+.3f} to {rmax:+.3f}")
    print(f"#300 gate (width < 1): {hi - lo < 1}; supported {lo > rmax}; one-rune IV excluded {hi < rmin + 1}")


if __name__ == "__main__":
    main()
