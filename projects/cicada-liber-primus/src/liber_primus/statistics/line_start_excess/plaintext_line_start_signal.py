"""Roadmap #035, on #034's synthetic pages: whether a finer word match (exact rune count, nearest ink widths) removes
the plaintext's own line-start signal, how much periodic keys leak it, and whether other texts carry it.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.plaintext_line_start_signal
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_start_location as ai1
from liber_primus.statistics.line_start_excess import line_start_synthetic_pages as am

NEAREST = 20
LONG = 12
SETS_FINE = 200
SETS_PERIOD = 100
SETS_TEXT = 50
PERIODS = (1, 2, 4, 8, 13)
SEGMENT = 15


def fine(want: list[list[int]], rest: list[list[int]], gw: np.ndarray, rng) -> np.ndarray:
    """Return NULLS rows of indices into rest, each from the nearest-width words of the wanted word's rune count."""
    size = np.minimum([len(w) for w in rest], LONG)
    ink = np.array([gw[w].sum() for w in rest])
    out = np.empty((ai1.NULLS, len(want)), int)
    for j, w in enumerate(want):
        # No word of that rune count: the nearest count present stands in.
        pool = np.flatnonzero(size == size[np.argmin(np.abs(size - min(len(w), LONG)))])
        near = pool[np.argsort(np.abs(ink[pool] - gw[w].sum()), kind="stable")[:NEAREST]]
        out[:, j] = near[rng.integers(len(near), size=ai1.NULLS)]
    return out


def score(want: list[list[int]], rest: list[list[int]], idx: np.ndarray, level: float) -> tuple[float, float, float]:
    """Return the opening first-rune IoC, its null mean and the null's given percentile."""
    obs = af2.ioc(np.array([[w[0] for w in want]]))[0]
    null = af2.ioc(np.array([w[0] for w in rest])[idx])
    return float(obs), float(null.mean()), float(np.percentile(null, level))


def width(want: list[list[int]], rest: list[list[int]], gw: np.ndarray, rng) -> np.ndarray:
    """Return a width-matched draw of rest words for the opening words."""
    edges = np.quantile([gw[w].sum() for w in want + rest], np.linspace(0, 1, ai1.DECILES + 1)[1:-1])
    return ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)


def sets(text: list[list[int]], n: int, cycle: bool, family: str, periods: tuple[int, ...], match, env, rng):
    """Return (IoC, null mean, 99th percentile) rows for n synthetic sets of the text."""
    gw, counts, limit, space = env
    total, rows = sum(counts), []
    for _ in range(n):
        start = int(rng.integers(len(text) if cycle else len(text) - total + 1))
        plain = [text[(start + i) % len(text)] for i in range(total)]
        want, rest = am.synthetic(
            plain=plain, counts=counts, family=family, periods=periods, gw=gw, limit=limit, space=space, rng=rng
        )
        rows.append(score(want=want, rest=rest, idx=match(want=want, rest=rest, gw=gw, rng=rng), level=99))
    return np.array(rows)


def main() -> None:
    """Test the fine match, periodic-key leakage and other texts for the line-start signal."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras = af3.paragraphs(pages=af1.pages())
    counts = [sum(len(x) for x in p) for p in paras]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    env = (gw, counts, limit, space)
    texts = k1.texts()
    solved = texts.pop("solved Liber Primus")
    print(f"python {sys.version.split()[0]}; nulls {ai1.NULLS}; nearest {NEAREST}; solved words {len(solved)}")
    print("AN1 fine match, share above the 99th percentile:")
    rates = {}
    for family in ("plain", "vigenere", "stream"):
        r = sets(text=solved, n=SETS_FINE, cycle=True, family=family, periods=am.PERIODS, match=fine, env=env, rng=rng)
        rates[family] = float(np.mean(r[:, 0] > r[:, 2]))
        print(f"   {family}: {rates[family]:.3f}; IoC mean {r[:, 0].mean():.3f}, null mean {r[:, 1].mean():.3f}")
    opening, rest = ai1.words()
    if max(rates.values()) <= 0.05:
        want = [w for w, _, _ in opening]
        obs, mean, line = score(want=want, rest=rest, idx=fine(want=want, rest=rest, gw=gw, rng=rng), level=99)
        print(
            f"   AG1 rerun: words {len(want)}; IoC {obs:.3f}; null mean {mean:.3f}, 99th {line:.3f}; above {obs > line}"
        )
        for name, segs in ai1.HALVES.items():
            want = [w for w, _, s in opening if s in segs]
            obs, mean, line = score(want=want, rest=rest, idx=fine(want=want, rest=rest, gw=gw, rng=rng), level=95)
            print(f"   {name}, descriptive: words {len(want)}; IoC {obs:.3f}; null mean {mean:.3f}, 95th {line:.3f}")
    else:
        print("   the plaintext or a keyed rate is above 0.05: AG1 is not rerun")
    print("AN2 excess of the opening first-rune IoC over its null mean, width match, descriptive:")
    for p in PERIODS:
        r = sets(text=solved, n=SETS_PERIOD, cycle=True, family="vigenere", periods=(p,), match=width, env=env, rng=rng)
        print(
            f"   Vigenère period {p}: {np.mean(r[:, 0] - r[:, 1]):+.3f}; above the 99th {np.mean(r[:, 0] > r[:, 2]):.3f}"
        )
    r = sets(text=solved, n=SETS_PERIOD, cycle=True, family="plain", periods=(), match=width, env=env, rng=rng)
    print(f"   plaintext: {np.mean(r[:, 0] - r[:, 1]):+.3f}")
    edges = np.quantile([gw[w].sum() for w, _, _ in opening] + [gw[w].sum() for w in rest], np.linspace(0, 1, 11)[1:-1])
    for label, want in (
        ("unsolved pages", [w for w, _, _ in opening]),
        (f"segment {SEGMENT}", [w for w, _, s in opening if s == SEGMENT]),
    ):
        obs, mean, _ = score(
            want=want, rest=rest, idx=ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng), level=99
        )
        print(f"   {label}: {obs - mean:+.3f} ({len(want)} words)")
    print(
        "AN3 unenciphered texts, width match, share above the 99th percentile, descriptive (solved text 0.140 in AM):"
    )
    for name, text in texts.items():
        if len(text) < sum(counts):
            continue
        r = sets(text=text, n=SETS_TEXT, cycle=False, family="plain", periods=(), match=width, env=env, rng=rng)
        print(f"   {name}: {np.mean(r[:, 0] > r[:, 2]):.3f}; excess {np.mean(r[:, 0] - r[:, 1]):+.3f}")


if __name__ == "__main__":
    main()
