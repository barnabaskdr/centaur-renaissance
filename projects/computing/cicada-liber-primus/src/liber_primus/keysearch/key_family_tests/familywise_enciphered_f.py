"""Roadmap #145: #144's key-family test with F enciphered, 400 windows, three seeds and each statistic at its
0.25-99.75% range. A family failing in all three seeds is pruned, passing in all three admitted, provided both
uniform-key variants pass everywhere.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.key_family_tests.familywise_enciphered_f
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.keysearch.key_family_tests import key_family_fingerprint as r144

SEEDS = (1, 2, 3)


def _verdict(per: list[list[str]]) -> str:
    return "pruned" if all(per) else "admitted" if not any(per) else "undecided"


def main() -> None:
    """Run the family test with F enciphered over three seeds and print each family verdict."""
    names = list(r144._keys())
    jobs = [(n, s, False, 400, seed, 0.25, "", "english", "") for seed in SEEDS for n in names for s in (False, True)]
    print(f"python {sys.version.split()[0]}; families {2 * len(names)}; seeds {SEEDS}; windows 400", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(r144.family, jobs))
    fails: dict[str, list[list[str]]] = {}
    for name, shifted, _q, _, bad, _ in res:
        fails.setdefault(f"{name}{' + word shift' if shifted else ''}", []).append(bad)
    for tag, per in fails.items():
        verdict = _verdict(per)
        print(f"   {tag:62s} {verdict:9s} {per}")
    reference = [t for t in fails if t.startswith("uniform random")]
    ok = all(not any(fails[t]) for t in reference)
    print(f"reference admitted in every seed: {ok}")
    for verdict in ("pruned", "admitted", "undecided"):
        tags = [
            t
            for t, per in fails.items()
            if verdict == ("pruned" if all(per) else "admitted" if not any(per) else "undecided")
        ]
        print(f"{verdict} {len(tags)}: {tags}")


if __name__ == "__main__":
    main()
