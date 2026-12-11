"""Round #342: unsolved word lengths against eight prose texts spelt in runes as written, or as uniformly random Latin
letters of each word's length then spelt in runes (a Latin-letter layer), by chi-square, with a solved plant.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.latin_letter_layer
"""

import re
import string
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods.unit_start_word_length import PROSE
from liber_primus.statistics.word_insertion_nulls.binomial_null_lengths import counts, words

LETTERS = np.array(list(string.ascii_uppercase))


def chi(c: np.ndarray, p: np.ndarray) -> float:
    """Return the chi-square of counts against a law."""
    e, o = list(p / p.sum() * c.sum()), list(c.astype(float))
    while len(e) > 2 and e[-1] < 5:
        e, o = [*e[:-2], e[-2] + e[-1]], [*o[:-2], o[-2] + o[-1]]
    return float(sum((a - b) ** 2 / b for a, b in zip(o, e, strict=True)))


def layer(ws: list[str], rng: np.random.Generator) -> list[int]:
    """Return the rune lengths of random Latin letters of each word length."""
    return [len(runes("".join(rng.choice(LETTERS, len(w))))) for w in ws]


def score(c: np.ndarray, models: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[tuple[str, float, float]]:
    """Return the chi-square of each text as written and with the Latin layer."""
    return [(name, chi(c=c, p=r), chi(c=c, p=lt)) for name, (r, lt) in models.items()]


def main() -> None:
    """Compare unsolved lengths with prose texts as written and through a Latin layer."""
    rng = np.random.default_rng(342)
    raw = k1.raw_texts()
    models = {}
    for name in PROSE:
        ws = re.findall(r"[A-Z]+", raw[name].upper())
        models[name] = (counts([len(runes(w)) for w in ws]) + 0.5, counts(layer(ws=ws, rng=rng)) + 0.5)
    solved = [lp.latin(list(w)) for ws in lp.plain_segments() for w in ws if w]
    plant = score(c=counts(layer(ws=solved, rng=rng)), models=models)
    gate = sum(lt < r for _, r, lt in plant) >= 6
    real = score(c=counts(words(segs=list(lp.UNSOLVED))), models=models)
    print(
        f"python {sys.version.split()[0]}; plant: Latin better in {sum(lt < r for _, r, lt in plant)} of 8; gate {gate}"
    )
    for (name, r, lt), (_, pr, plt) in zip(real, plant, strict=True):
        print(f"   {name}: unsolved chi rune-spelt {r:.1f}, Latin layer {lt:.1f}; plant {pr:.1f}, {plt:.1f}")
    nl = sum(lt < r for _, r, lt in real)
    print(f"#342 Latin better in {nl} of 8; supported {gate and nl >= 6}; excluded {gate and 8 - nl >= 6}")


if __name__ == "__main__":
    main()
