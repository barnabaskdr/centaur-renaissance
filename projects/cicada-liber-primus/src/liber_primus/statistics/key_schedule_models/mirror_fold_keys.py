"""Round #249: each segment or page as its own key, folded at the mirror or half a unit away; the chi-square against
flat of c_i +/- c_partner summed over units, against within-unit shuffles, with folded plants of segment 4.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.mirror_fold_keys
"""

import sys
from itertools import product

import numpy as np

from liber_primus.core import gematria as lp

NULLS, LINE = 200, 3.02
PLAIN4 = np.array([r for w in lp.plain_segments()[3] for r in w], dtype=np.int64)


def units() -> dict[str, list[np.ndarray]]:
    """Return the unsolved segments and pages as rune arrays."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    segs = text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]
    run = lambda t: np.array([lp.IDX[c] for c in t if c in lp.IDX], dtype=np.int64)  # noqa: E731 - local shorthand
    out = {"segments": [run(segs[i]) for i in lp.UNSOLVED], "pages": []}
    out["pages"] = [u for i in lp.UNSOLVED for u in map(run, segs[i].split("%")) if len(u) >= 20]
    return out


def partner(n: int, pairing: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the index arrays pairing each position with its mirror or half-unit partner."""
    if pairing == "mirror":
        i = np.arange(n // 2)
        return i, n - 1 - i
    h = n // 2
    return np.arange(h), np.arange(h) + h


def chi(us: list[np.ndarray], pairing: str, sign: int) -> float:
    """Return the chi-square of the partner sums or differences against flat."""
    total = 0.0
    for u in us:
        a, b = partner(n=len(u), pairing=pairing)
        cnt = np.bincount((u[a] + sign * u[b]) % lp.N, minlength=lp.N)
        e = len(a) / lp.N
        total += float(((cnt - e) ** 2 / e).sum())
    return total


def fold(p: np.ndarray, pairing: str, sign: int) -> np.ndarray:
    """Fold a plaintext unit with its partner under the sign to make a plant."""
    a, b = partner(n=len(p), pairing=pairing)
    c = p.copy()
    c[a], c[b] = (p[a] + sign * p[b]) % lp.N, (p[b] + sign * p[a]) % lp.N
    return c


def main() -> None:
    """Test each unit kind, pairing and sign against within-unit shuffles and plants."""
    rng = np.random.default_rng(249)
    us = units()
    print(f"python {sys.version.split()[0]}; segments {len(us['segments'])}; pages {len(us['pages'])}")
    for kind, pairing, sign in product(us, ("mirror", "half"), (1, -1)):
        real = chi(us=us[kind], pairing=pairing, sign=sign)
        null = [chi(us=[rng.permutation(u) for u in us[kind]], pairing=pairing, sign=sign) for _ in range(NULLS)]
        mu, sd = float(np.mean(null)), float(np.std(null))
        plant, pos = [], 0
        for u in us[kind]:
            take = min(len(u), len(PLAIN4) - pos) if kind == "pages" else (len(PLAIN4) if not plant else 0)
            if take >= 20:
                plant.append(fold(p=PLAIN4[pos : pos + take], pairing=pairing, sign=-sign))
                pos += take
            else:
                plant.append(u)
        zc = (chi(us=plant, pairing=pairing, sign=sign) - mu) / sd
        z = (real - mu) / sd
        print(
            f"{kind} {pairing} c_i {'+' if sign > 0 else '-'} c_partner: real {real:.1f}, null {mu:.1f} (sd {sd:.1f}), "
            f"z {z:+.2f}, past the line {z > LINE}; control z {zc:+.2f}, passes {zc > LINE}"
        )


if __name__ == "__main__":
    main()
