"""Round #564: an interrupted key that restarts after a rare cipher bigram puts the runes after each one in depth. Per
bigram, the 80-rune windows after its occurrences (each cut at the next occurrence) are matched column by column; z
against LP2's coincidence rate, max over 841 bigrams against 200 random-start nulls. Stages: power, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.interrupted_key
"""

import os

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, NULLS, PLANTS = lp.N, 200, 20
W = 80  # 20, 40, 80 and 160 tried on plants only: 8, 9, 12 and 11 of 20 over the line


def stream() -> np.ndarray:
    """Return the unsolved runes as one array."""
    return np.array([r for i in lp.UNSOLVED for w in lp.segments()[i][0] for r in w])


def windows(c: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Rows of up to W runes from each start, cut where the next start's trigger begins; -1 pads."""
    out = np.full((len(starts), W), -1)
    for r, s in enumerate(starts):
        end = min(s + W, len(c), starts[r + 1] - 2 if r + 1 < len(starts) else len(c))
        out[r, : max(0, end - s)] = c[s:end]
    return out


def z_score(win: np.ndarray, *, rate: float) -> float:
    """Return the coincidence z of the aligned windows at LP2 rate."""
    m = n = 0
    for j in range(W):
        col = win[:, j][win[:, j] >= 0]
        cnt = np.bincount(col, minlength=N)
        m += int((cnt * (cnt - 1) // 2).sum())
        n += len(col) * (len(col) - 1) // 2
    return (m - rate * n) / np.sqrt(rate * (1 - rate) * n) if n else 0.0


def bigram_starts(c: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """Map each repeated cipher bigram to the places just after its occurrences."""
    out: dict[tuple[int, int], list[int]] = {}
    for i in range(len(c) - 2):
        out.setdefault((int(c[i]), int(c[i + 1])), []).append(i + 2)
    return {k: np.array(v) for k, v in out.items() if len(v) >= 2}


def max_z(c: np.ndarray, *, rate: float) -> tuple[float, tuple[int, int], dict]:
    """Return the largest bigram z with its bigram and all the z by bigram."""
    zs = {k: z_score(windows(c, s), rate=rate) for k, s in bigram_starts(c).items()}
    k = max(zs, key=zs.__getitem__)
    return zs[k], k, zs


def null_line(c: np.ndarray, *, rate: float, rng: np.random.Generator) -> float:
    """Return the line from the maximum z over random-start nulls."""
    counts = [len(s) for s in bigram_starts(c).values()]
    maxes = []
    for _ in range(NULLS):
        z = [z_score(windows(c, np.sort(rng.choice(len(c) - 2, size=m, replace=False)) + 2), rate=rate) for m in counts]
        maxes.append(max(z))
    return float(np.quantile(maxes, 0.99))


def plant(plain: list[int], n: int, rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int]]:
    """English under a uniform key with the skip rule, the key index reset after each occurrence of trigger T."""
    key = rng.integers(N, size=4 * n)
    t = (int(rng.integers(N)), int(rng.integers(N)))
    out, j = [], 0
    for pr in plain[:n]:
        c = (pr + key[j]) % N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + key[j]) % N
            j += 1
        out.append(int(c))
        if len(out) >= 2 and (out[-2], out[-1]) == t:
            j = 0
    return np.array(out), t


def main() -> None:
    """Run the STAGE env stage: power or real."""
    stage = os.environ["STAGE"]
    rng = np.random.default_rng(564)
    c = stream()
    f = np.bincount(c, minlength=N) / len(c)
    rate = float((f**2).sum())
    line = null_line(c, rate=rate, rng=rng)
    print(
        f"LP2 runes {len(c)}; coincidence rate {rate:.5f}; null line (99%, max over bigrams) z {line:.2f}", flush=True
    )
    text = " ".join((lp.RAW / "keytexts" / name).read_text(errors="ignore") for name in ("agrippa.txt", "geb.txt"))
    plain = [r for w in spell(text, spelling="cw") for r in w]
    found = 0
    for p in range(PLANTS):
        pc, t = plant(plain[p * len(c) :], len(c), rng)
        top, k, zs = max_z(pc, rate=rate)
        found += zs.get(t, 0.0) > line
        print(f"plant {p}: trigger {t} z {zs.get(t, 0.0):.2f}, top {k} z {top:.2f}", flush=True)
    print(f"plants over the line {found} of {PLANTS}", flush=True)
    if stage != "real":
        return
    rules_clean("564")
    top, k, zs = max_z(c, rate=rate)
    order = sorted(zs, key=lambda b: -zs[b])[:5]
    print(f"real: max z {top:.2f} at {k} against line {line:.2f}; hit {top > line}")
    for b in order:
        print(f"  {b} occurrences {len(bigram_starts(c)[b])} z {zs[b]:.2f}")


if __name__ == "__main__":
    main()
