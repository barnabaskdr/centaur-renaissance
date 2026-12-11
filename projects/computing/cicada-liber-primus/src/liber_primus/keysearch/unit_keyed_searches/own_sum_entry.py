"""Round #318: each sentence or clause decrypted with φ(p) entered at pi(S), S or S - 1 for every prime S its length
allows, counting units whose decrypt sums to its own S, against within-unit shuffles and a segment-4 plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.own_sum_entry
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback.running_sum_totient_key import PLAIN
from liber_primus.keysearch.unit_keyed_searches.unit_entry_point import LENGTH, STREAMS, layout

REPS = 50
PV = np.array(lp.primes(lp.N))
PHI = STREAMS["phi(p)"]
_SIEVE = np.ones(400_000, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 633):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
PRIMES = np.flatnonzero(_SIEVE)


def units(runes: list[int], labels: list[int]) -> list[np.ndarray]:
    """Return the runes grouped by unit label."""
    if len(runes) != len(labels):
        raise ValueError(f"runes {len(runes)} against layout {len(labels)}")
    lab = np.array(labels)
    return [np.array(runes)[lab == u] for u in np.unique(lab)]


def consistent(c: np.ndarray) -> list[tuple[int, str, int]]:
    """Return the (S, entry form, sign) triples whose decrypt sums to its own S."""
    n = len(c)
    s = PRIMES[(2 * n <= PRIMES) & (109 * n >= PRIMES)]
    forms = {"pi(S)": np.searchsorted(PRIMES, s), "S": s, "S-1": s - 1}
    out = []
    for form, off in forms.items():
        k = PHI[(off[:, None] + np.arange(n)[None, :]) % LENGTH]
        for sign in (1, -1):
            d = (c[None, :] - sign * k) % lp.N
            for j in np.flatnonzero(PV[d].sum(axis=1) == s):
                out.append((int(s[j]), form, sign))
    return out


def count(us: list[np.ndarray]) -> int:
    """Return the number of units with at least one consistent entry."""
    return sum(bool(consistent(c=u)) for u in us)


def main() -> None:
    """Plant segment 4, then count consistent units in the real text against shuffled nulls."""
    rng = np.random.default_rng(318)
    seg4 = lp.SOLVED_PLAIN[3]
    plain = units(runes=PLAIN[3], labels=layout(i=seg4)["sentence"])
    plant, prime_sum = [], 0
    for p in plain:
        s = int(PV[p].sum())
        if _SIEVE[s]:
            prime_sum += 1
            k = PHI[(np.searchsorted(PRIMES, s) + np.arange(len(p))) % LENGTH]
        else:
            k = rng.integers(0, lp.N, len(p))
        plant.append((p + k) % lp.N)
    hits = sum((int(PV[p].sum()), "pi(S)", 1) in consistent(c=c) for p, c in zip(plain, plant, strict=True))
    pnull = [count(us=[rng.permutation(u) for u in plant]) for _ in range(REPS)]
    gate = hits >= 0.9 * prime_sum and count(us=plant) > max(pnull)
    print(f"python {sys.version.split()[0]}; plant prime-sum sentences {prime_sum}, recovered {hits}", flush=True)
    print(f"   plant count {count(us=plant)} against shuffles max {max(pnull)}; gate {gate}", flush=True)
    support = False
    for arm in ("sentence", "clause"):
        us = []
        for i in lp.UNSOLVED:
            us += units(runes=[r for w in lp.segments()[i][0] for r in w], labels=layout(i=i)[arm])
        real = count(us=us)
        null = [count(us=[rng.permutation(u) for u in us]) for _ in range(REPS)]
        support |= real > max(null)
        print(
            f"   {arm}s {len(us)}: self-consistent {real}; shuffles mean {np.mean(null):.1f}, max {max(null)}",
            flush=True,
        )
        if real > max(null):
            for u in us:
                for s, form, sign in consistent(c=u)[:1]:
                    print(f"      S {s} {form} sign {sign:+d} n {len(u)}")
    print(f"#318 gate {gate}; support {gate and support}")


if __name__ == "__main__":
    main()
