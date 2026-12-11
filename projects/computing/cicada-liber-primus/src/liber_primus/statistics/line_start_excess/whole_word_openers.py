"""Roadmap #037: #035.1's fine match calibrated on uncycled outside texts (then #028.1 under it, if calibrated), and
whether the line openers repeat whole words more often than width-matched words do.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.whole_word_openers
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
from liber_primus.statistics.line_start_excess import plaintext_line_start_signal as an

SETS = 50
RATE = 0.05


def pairs(ids: np.ndarray) -> np.ndarray:
    """Return the number of equal pairs in each row."""
    s = np.sort(ids, axis=1)
    out = np.zeros(len(s), int)
    for row, x in enumerate(s):
        _, n = np.unique(x, return_counts=True)
        out[row] = int((n * (n - 1) // 2).sum())
    return out


def main() -> None:
    """Calibrate the fine match on outside texts and test whole-word repeats among openers."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras = af3.paragraphs(pages=af1.pages())
    counts = [sum(len(x) for x in p) for p in paras]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    env = (gw, counts, limit, space)
    print(f"python {sys.version.split()[0]}; nulls {ai1.NULLS}; sets {SETS} per text")
    print("AP1 fine match on uncycled unenciphered texts, share above the 99th percentile:")
    above = []
    for name, text in k1.texts().items():
        if len(text) < sum(counts) or name == "solved Liber Primus":
            continue
        r = an.sets(text=text, n=SETS, cycle=False, family="plain", periods=(), match=an.fine, env=env, rng=rng)
        above += list(r[:, 0] > r[:, 2])
        print(f"   {name}: {np.mean(r[:, 0] > r[:, 2]):.3f}")
    pooled = float(np.mean(above))
    print(f"   pooled over {len(above)} sets: {pooled:.3f}; calibrated {pooled <= RATE}")
    opening, rest = ai1.words()
    want = [w for w, _, _ in opening]
    if pooled <= RATE:
        obs, mean, line = an.score(want=want, rest=rest, idx=an.fine(want=want, rest=rest, gw=gw, rng=rng), level=99)
        print(
            f"   AG1 under the fine match: IoC {obs:.3f}; null mean {mean:.3f}, 99th {line:.3f}; survives {obs > line}"
        )
    else:
        print("   not calibrated: AG1 is not rerun")
    ids: dict[tuple[int, ...], int] = {}
    want_ids = np.array([ids.setdefault(tuple(w), len(ids)) for w in want])
    rest_ids = np.array([ids.setdefault(tuple(w), len(ids)) for w in rest])
    edges = np.quantile([gw[w].sum() for w in want + rest], np.linspace(0, 1, ai1.DECILES + 1)[1:-1])
    idx = ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)
    obs = int(pairs(want_ids[None, :])[0])
    null = pairs(rest_ids[idx]) - pairs(idx)
    p = float(np.mean(null >= obs))
    print(f"AP2 identical opening-word pairs {obs}; null mean {null.mean():.1f}, 99th {np.percentile(null, 99):.0f}")
    print(f"   p {p:.4f}; whole words {p < 0.01}")
    once = list({tuple(w): w for w in want}.values())
    print(
        f"   descriptive: {len(once)} distinct opening words; "
        f"first-rune IoC {af2.ioc(np.array([[w[0] for w in once]]))[0]:.3f}"
    )


if __name__ == "__main__":
    main()
