"""Round #537: is the key a seeded shuffle of {0..28} repeated per segment or page? A balanced key under-disperses unit
rune counts; T sums each unit's chi-square against n/29. Null: English under uniform keys, plants under dealt keys,
both with the skip rule. Stages: gate (null and plants), real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.page_reuse.balanced_key_dispersion
"""

import os

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, NULLS, PLANTS, SKIP = lp.N, 300, 100, 0.81
FORMS = {"segments": "seg", "pages": "page"}


def chi(c: np.ndarray, units: list[np.ndarray]) -> float:
    """Return the summed chi-square of unit rune counts against n/29."""
    t = 0.0
    for idx in units:
        n = np.bincount(c[idx], minlength=N)
        e = len(idx) / N
        t += float(((n - e) ** 2 / e).sum())
    return t


def encipher(p: np.ndarray, *, key: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Encipher a plaintext under a key with the skip rule."""
    out, j = np.empty(len(p), dtype=np.int64), 0
    for i, x in enumerate(p.tolist()):
        y = (x + int(key[j])) % N
        j += 1
        if i and y == out[i - 1] and rng.random() < SKIP:
            y = (x + int(key[j])) % N
            j += 1
        out[i] = y
    return out


def simulate(flat: np.ndarray, *, units: list[np.ndarray], total: int, dealt: bool, rng: np.random.Generator) -> float:
    """Simulate T for English under a uniform or dealt balanced key."""
    q, at = np.empty(total, dtype=np.int64), int(rng.integers(0, len(flat) - total))
    for idx in units:
        n = len(idx)
        key = rng.permutation(np.tile(np.arange(N), 2 * n // N + 2)) if dealt else rng.integers(0, N, size=2 * n + 2)
        q[idx] = encipher(flat[at : at + n], key=key, rng=rng)
        at += n
    return chi(q, units)


def main() -> None:
    """Run the STAGE env stage: gate or real."""
    stage = os.environ["STAGE"]
    c, lay = s1.unsolved()
    flat = np.array([r for w in english() for r in w], dtype=np.int64)
    rng = np.random.default_rng(537)
    for form, attr in FORMS.items():
        lab = getattr(lay, attr)
        units = [np.flatnonzero(lab == u) for u in np.unique(lab)]
        null = np.array([simulate(flat, units=units, total=len(c), dealt=False, rng=rng) for _ in range(NULLS)])
        line = float(np.quantile(null, 0.01))
        plants = np.array([simulate(flat, units=units, total=len(c), dealt=True, rng=rng) for _ in range(PLANTS)])
        power = float((plants < line).mean())
        print(
            f"{form}: {len(units)} units; null mean {null.mean():.1f} sd {null.std():.1f}, line {line:.1f}; "
            f"plants mean {plants.mean():.1f}; power {power:.2f}",
            flush=True,
        )
        if stage == "real" and power >= 0.8:
            b.rules_clean("537")
            t = chi(c, units)
            print(f"{form}: LP2 T {t:.1f}, z {(t - null.mean()) / null.std():.2f}, {'below' if t < line else 'above'}")


if __name__ == "__main__":
    main()
