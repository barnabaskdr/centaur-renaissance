"""Roadmap #034: #030's first-rune test on synthetic pages (the solved plaintext enciphered with random Vigenère and
skip-rule stream keys, rewrapped by #027.3's balanced rule at the unsolved measure) for false alarms and power.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.line_start_synthetic_pages
"""

import itertools
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_start_location as ai1

SETS = 200
PERIODS = (8, 13)
RATE = 0.81
FAMILIES = ("vigenere", "stream", "control", "plain")
AG1_MARGIN = 1.085 - 1.059


def encipher(plain: list[int], *, family: str, periods: tuple[int, ...], rng: np.random.Generator) -> list[int]:
    """Encipher the rune stream by the family's key; the control enciphers like the stream family."""
    if family == "plain":
        return list(plain)
    if family == "vigenere":
        k = rng.integers(lp.N, size=int(rng.choice(periods)))
        return [(p + int(k[i % len(k)])) % lp.N for i, p in enumerate(plain)]
    k = rng.integers(lp.N, size=2 * len(plain))
    out, j = [], 0
    for p in plain:
        c = (p + int(k[j])) % lp.N
        j += 1
        if out and c == out[-1] and rng.random() < RATE:
            c = (p + int(k[j])) % lp.N
            j += 1
        out.append(c)
    return out


def synthetic(
    plain: list[list[int]],
    *,
    counts: list[int],
    family: str,
    periods: tuple[int, ...],
    gw: np.ndarray,
    limit: float,
    space: float,
    rng,
) -> tuple[list[list[int]], list[list[int]]]:
    """Return one set's enciphered opening words and pool, the plaintext words laid out in the given paragraphs."""
    out_open, out_rest = [], []
    order = rng.permutation(counts)
    flat = encipher(plain=[r for w in plain for r in w], family=family, periods=periods, rng=rng)
    cipher, pos = [], 0
    for w in plain:
        cipher.append(flat[pos : pos + len(w)])
        pos += len(w)
    k0, at = int(rng.integers(lp.N)), 0
    for n in order:
        ws, pw = cipher[at : at + n], plain[at : at + n]
        at += n
        cuts = sorted(af3.optimal(w=np.array([gw[w].sum() for w in ws]), space=space, limit=limit))
        bounds = [0, *cuts, len(ws)]
        for a, b in itertools.pairwise(bounds):
            if sum(map(len, ws[a:b])) > max(af2.POSITIONS):
                first = ws[a] if family != "control" else [(pw[a][0] + k0) % lp.N, *ws[a][1:]]
                out_open.append(first)
                out_rest += ws[a + 1 : b]
            else:
                out_rest += ws[a:b]
        out_rest += ws[bounds[-2] :]
    return out_open, out_rest


def score(want: list[list[int]], rest: list[list[int]], gw: np.ndarray, rng) -> tuple[float, float]:
    """Return the opening first-rune IoC and its width-matched null's 99th percentile."""
    edges = np.quantile([gw[w].sum() for w in want + rest], np.linspace(0, 1, ai1.DECILES + 1)[1:-1])
    obs = af2.ioc(np.array([[w[0] for w in want]]))[0]
    null = af2.ioc(np.array([w[0] for w in rest])[ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)])
    return float(obs), float(np.percentile(null, 99))


def main() -> None:
    """Test the first-rune excess on synthetic pages for false alarms and power."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras = af3.paragraphs(pages=af1.pages())
    counts = [sum(len(x) for x in p) for p in paras]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    text = [w for ws in lp.plain_segments() for w in ws]
    print(f"python {sys.version.split()[0]}; sets {SETS}; nulls {ai1.NULLS}; plaintext words {len(text)}")
    print(f"paragraphs {len(paras)}, words {sum(counts)}; separator {space:.0f} px, limit {limit:.0f} px")
    for family in FAMILIES:
        rows = []
        for _ in range(SETS):
            start = int(rng.integers(len(text)))
            plain = [text[(start + i) % len(text)] for i in range(sum(counts))]
            want, rest = synthetic(
                plain=plain, counts=counts, family=family, periods=PERIODS, gw=gw, limit=limit, space=space, rng=rng
            )
            rows.append((len(want), *score(want=want, rest=rest, gw=gw, rng=rng)))
        n, obs, line = np.array(rows).T
        margin = obs - line
        print(
            f"{family}: opening words mean {n.mean():.0f}; IoC mean {obs.mean():.3f}, 99th-percentile line mean "
            f"{line.mean():.3f}; above the line {np.mean(margin > 0):.3f}; "
            f"margin >= AG1's {np.mean(margin >= AG1_MARGIN):.3f}"
        )
    print("AM1 counts as an artifact if vigenere or stream exceeds 0.05; AM2 needs control at 0.80 or more")


if __name__ == "__main__":
    main()
