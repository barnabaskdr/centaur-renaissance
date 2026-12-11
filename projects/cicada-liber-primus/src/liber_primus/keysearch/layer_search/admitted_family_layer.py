"""Roadmap #146: #142's solved-key layer (FIRFUMFERENFE or DIVINITY) over key families #145 admitted, in #145's
setting. A layer failing in all three seeds over a base that passes alone is bounded out over that base.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.admitted_family_layer
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.keysearch.key_family_tests import familywise_enciphered_f as r145
from liber_primus.keysearch.key_family_tests import key_family_fingerprint as r144

BASES = (
    ("Emerson, Self-Reliance :: prime", True),
    ("Hofstadter, Gödel, Escher, Bach :: rune", True),
    ("Emerson, Self-Reliance :: word GP sum", False),
    ("Hofstadter, Gödel, Escher, Bach :: step", False),
    ("bytes 2012/cicada.jpg reject", False),
    ("uniform random", False),
)
LAYERS = ("", "FIRFUMFERENFE", "DIVINITY")


def main() -> None:
    """Search each admitted base with each layer over the seeds and print each verdict."""
    jobs = [
        (n, s, False, 400, seed, 0.25, lay, "english", "") for n, s in BASES for lay in LAYERS for seed in r145.SEEDS
    ]
    print(f"python {sys.version.split()[0]}; bases {len(BASES)}; seeds {r145.SEEDS}; windows 400", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(r144.family, jobs))
    fails: dict[tuple[str, str], list[list[str]]] = {}
    for job, (name, shifted, q, _, bad, _) in zip(jobs, res, strict=True):
        fails.setdefault((f"{name}{' + word shift' if shifted else ''}", job[6] or "alone"), []).append(bad)
        print(f"   {name:42s} shift {shifted!s:5s} layer {job[6] or 'alone':13s} seed {job[4]} q {q:.3f} fails {bad}")
    for (tag, lay), per in fails.items():
        print(f"{tag:56s} {lay:13s} {r145._verdict(per)}")


if __name__ == "__main__":
    main()
