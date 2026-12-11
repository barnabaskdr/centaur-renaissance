"""Roadmap #147: #145's key-family test on Latin (Caesar) and Old English (Beowulf) plaintext windows, per language: a
family failing in all three seeds is pruned for that language, provided both uniform-key variants pass everywhere.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.family_test_other_languages
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.keysearch.key_family_tests import familywise_enciphered_f as r145
from liber_primus.keysearch.key_family_tests import key_family_fingerprint as r144

LANGUAGES = ("latin", "old english")


def main() -> None:
    """Run the family test per language and seed and print each family verdict."""
    names = list(r144._keys())
    jobs = [
        (n, s, False, 400, seed, 0.25, "", lang, "")
        for lang in LANGUAGES
        for seed in r145.SEEDS
        for n in names
        for s in (False, True)
    ]
    print(f"python {sys.version.split()[0]}; families {2 * len(names)}; languages {LANGUAGES}", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(r144.family, jobs))
    fails: dict[tuple[str, str], list[list[str]]] = {}
    qs: dict[tuple[str, str], list[float]] = {}
    for job, (name, shifted, q, _, bad, _) in zip(jobs, res, strict=True):
        key = (job[7], f"{name}{' + word shift' if shifted else ''}")
        fails.setdefault(key, []).append(bad)
        qs.setdefault(key, []).append(q)
    for lang in LANGUAGES:
        rows = {t: per for (lg, t), per in fails.items() if lg == lang}
        ok = all(not any(per) for t, per in rows.items() if t.startswith("uniform random"))
        print(f"{lang}: reference admitted in every seed: {ok}")
        for tag, per in rows.items():
            q = sum(qs[(lang, tag)]) / 3
            print(f"   {tag:62s} q {q:.3f} {r145._verdict(per):9s} {per}")
        for verdict in ("pruned", "admitted", "undecided"):
            tags = [t for t, per in rows.items() if r145._verdict(per) == verdict]
            print(f"{lang} {verdict} {len(tags)}: {tags}")


if __name__ == "__main__":
    main()
