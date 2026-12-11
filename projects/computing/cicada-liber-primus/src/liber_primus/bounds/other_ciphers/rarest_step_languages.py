"""Roadmap #015.12: #006.6's rarest-step bound in the languages the makers' profile leaves open. Each Gutenberg text
becomes Gematria Primus runes by the English digraph rules after accents are stripped (ł, ß, æ and ø spelt out) and
Cyrillic is romanised; a bound below the pages' 0.0066 reopens the additive families.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.rarest_step_languages
"""

import re

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.bounds.other_ciphers import alberti_disk as la
from liber_primus.bounds.other_ciphers import alternative_groups as n1
from liber_primus.core import gematria as lp

SPELL = {"Ł": "L", "ß": "SS", "Æ": "AE", "Ø": "OE", "Œ": "OE"}
CYRILLIC = dict(
    zip(
        "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯІѢѲѴ",
        [
            "A",
            "B",
            "V",
            "G",
            "D",
            "E",
            "E",
            "ZH",
            "Z",
            "I",
            "I",
            "K",
            "L",
            "M",
            "N",
            "O",
            "P",
            "R",
            "S",
            "T",
            "U",
            "F",
            "KH",
            "TS",
            "CH",
            "SH",
            "SHCH",
            "_",
            "Y",
            "_",
            "E",
            "IU",
            "IA",
            "I",
            "E",
            "F",
            "I",
        ],
        strict=True,
    )
)
TEXTS = (
    ("French, Les misérables I (Gutenberg 17489)", "pg17489.txt"),
    ("German, Die Verwandlung (Gutenberg 22367)", "pg22367.txt"),
    ("Spanish, Don Quijote (Gutenberg 2000)", "pg2000.txt"),
    ("Dutch, Napoleon (Gutenberg 27883)", "pg27883.txt"),
    ("Polish, Pan Tadeusz (Gutenberg 31536)", "pg31536.txt"),
    ("Welsh, Cartrefi Cymru (Gutenberg 3680)", "pg3680.txt"),
    ("Irish, Prátaí Ṁíċíl Ṫaiḋg (Gutenberg 79830)", "pg79830.txt"),
    ("Russian, Moskoviia (Gutenberg 30774), romanised", "pg30774.txt"),
    ("Finnish, Kalevala (Gutenberg 7000)", "pg7000.txt"),
)


def prepare(text: str) -> str:
    """Upper-case a text, spell out special letters and romanise Cyrillic."""
    text = text.upper()
    for a, b in SPELL.items():
        text = text.replace(a, b)
    return "".join(CYRILLIC.get(ch, ch) for ch in text).replace("_", "")


def main() -> None:
    """Report the rarest-step bound for each language text."""
    print(f"observed unsolved doublet rate {e6.OBSERVED}; bound = min over d of the plaintext difference share")
    for name, f in TEXTS:
        ws = e6.words(prepare(e6.body(f)))
        e6.report(name=name, stream=[r for w in ws for r in w])
    ws = e6.words(prepare(re.sub(r"[A-Za-z]", " ", e6.body("pg30774.txt"))))
    finnish_fingerprint()
    print(f"   Russian check: {sum(len(w) for w in ws)} runes left once Latin letters are removed (Cyrillic only)")


def finnish_fingerprint() -> None:
    """Fingerprint the one additive key that meets the bound under Finnish: step 7 at rate q, else a random step."""
    ws = e6.words(prepare(e6.body("pg7000.txt")))
    stream = np.array([r for w in ws for r in w])
    starts = np.zeros(len(stream), bool)
    starts[np.cumsum([0] + [len(w) for w in ws[:-1]])] = True
    n = len(la.T.c)
    obs = n1.fp(c=la.T.c, ws=la.T.starts["word"])
    rng = np.random.default_rng(3301)
    d = e6.shares([int(x) for x in stream])
    step = (-int(d.argmin())) % lp.N
    q = (1 / lp.N - e6.OBSERVED) / (1 / lp.N - d.min())
    fps = []
    for o in rng.integers(0, len(stream) - n, size=200):
        jumps = np.where(rng.random(n) < q, step, rng.integers(lp.N, size=n))
        c = (stream[o : o + n] + np.cumsum(jumps)) % lp.N
        fps.append(n1.fp(c=c, ws=starts[o : o + n]))
    bad = [
        k
        for k in obs
        if k != "pairs"
        and not np.percentile([f[k] for f in fps], 2.5) <= obs[k] <= np.percentile([f[k] for f in fps], 97.5)
    ]
    print(
        f"Finnish key, step {step} at rate {q:.3f}: doublet share {np.mean([f['doublet share'] for f in fps]):.4f}; "
        f"fails {bad or 'nothing'}"
    )


if __name__ == "__main__":
    main()
