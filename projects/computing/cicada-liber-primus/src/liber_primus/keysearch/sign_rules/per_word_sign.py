"""Roadmap #149: a per-word sign, c = p + sigma*k + s with sigma set by the word's own numbers, over #146's English
bases in #145's setting. A sign rule failing in all three seeds over every passing base is bounded out.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.sign_rules.per_word_sign
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.keysearch.key_family_tests import familywise_enciphered_f as r145
from liber_primus.keysearch.key_family_tests import key_family_fingerprint as r144
from liber_primus.keysearch.layer_search import admitted_family_layer as r146

SIGNS = ("", "index parity", "prime mod 4", "GP sum parity", "random bit")


def main() -> None:
    """Run every base, sign rule and seed, then print each rule's verdict."""
    jobs = [
        (n, s, False, 400, seed, 0.25, "", "english", sg) for n, s in r146.BASES for sg in SIGNS for seed in r145.SEEDS
    ]
    print(f"python {sys.version.split()[0]}; bases {len(r146.BASES)}; seeds {r145.SEEDS}; windows 400", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(r144.family, jobs))
    fails: dict[tuple[str, str], list[list[str]]] = {}
    for job, (name, shifted, q, _, bad, _) in zip(jobs, res, strict=True):
        fails.setdefault((f"{name}{' + word shift' if shifted else ''}", job[8] or "none"), []).append(bad)
        print(f"   {name:42s} shift {shifted!s:5s} sign {job[8] or 'none':13s} seed {job[4]} q {q:.3f} fails {bad}")
    for (tag, sg), per in fails.items():
        print(f"{tag:56s} {sg:13s} {r145._verdict(per)}")


if __name__ == "__main__":
    main()
