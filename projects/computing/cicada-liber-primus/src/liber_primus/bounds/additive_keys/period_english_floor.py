"""The additive-key doublet floor on a large period English corpus, under the rule frozen in probe.md (2026-12-07):
300 seeded Gutenberg texts by authors born 1800-1899, transliterated into runes, cut into windows the size of the
unsolved pages; the share of windows whose floor could give 86 or fewer doublets decides the verdict.
"""

import csv
import gzip
import io
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import binom

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.plaintext import gutenberg_scan as gs

TEXTS = 300
SEED = 20261207
PAIRS, DOUBLETS = 12_947, 86
WINDOWS_PER_TEXT = 5
B = 10_000
BORN = re.compile(r"(1[89]\d\d)\??-")


def corpus() -> list[int]:
    """Return 300 English text numbers by first authors born 1800-1899, drawn with the frozen seed."""
    with gzip.open(gs.CATALOG, "rt", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Type"] == "Text" and r["Language"] == "en"]
    keep = []
    for r in rows:
        m = BORN.search(r["Authors"].split(";")[0])
        if m and 1800 <= int(m.group(1)) <= 1899:
            keep.append(int(r["Text#"]))
    return [int(x) for x in np.random.default_rng(SEED).choice(sorted(keep), size=TEXTS, replace=False)]


def floors(n: int) -> list[float] | None:
    """Return the rarest-step share of each of a text's first five whole windows, or None when the fetch fails."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(gs.MIRROR.format(n=n), timeout=60) as r:
                raw = io.TextIOWrapper(r, encoding="utf-8", errors="replace").read()
            break
        except OSError:
            time.sleep(5 * (attempt + 1))
    else:
        return None
    stream = np.array([x for w in e6.words(gs.body(raw)) for x in w], dtype=np.int64)
    out = []
    for i in range(min(WINDOWS_PER_TEXT, len(stream) // (PAIRS + 1))):
        w = stream[i * (PAIRS + 1) : (i + 1) * (PAIRS + 1)]
        out.append(float(np.bincount(np.diff(w) % lp.N, minlength=lp.N).min() / PAIRS))
    return out


def main() -> None:
    """Fetch the corpus and print the window floors, the frozen statistic with a text bootstrap and the verdict."""
    ids = corpus()
    with ThreadPoolExecutor(max_workers=8) as ex:
        got = dict(zip(ids, ex.map(floors, ids), strict=True))
    failed = [n for n, f in got.items() if f is None]
    per_text = [np.array(f) for f in got.values() if f]
    print(f"texts drawn {len(ids)}; fetch failed {len(failed)}; with at least one window {len(per_text)}")
    allf = np.concatenate(per_text)
    p = binom.cdf(DOUBLETS, PAIRS, allf)
    print(f"windows {len(allf)} of {PAIRS} pairs; observed {DOUBLETS / PAIRS:.4f}")
    q = np.quantile(allf, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    print("window floor quantiles 0/5/25/50/75/95/100%: " + " ".join(f"{x:.4f}" for x in q))
    print(f"windows with floor below observed rate: {(allf < DOUBLETS / PAIRS).mean():.4f}")
    s = float((p >= 0.05).mean())
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(B):
        pick = rng.integers(0, len(per_text), size=len(per_text))
        f = np.concatenate([per_text[i] for i in pick])
        boot.append(float((binom.cdf(DOUBLETS, PAIRS, f) >= 0.05).mean()))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    print(f"S = share of windows with P(<= {DOUBLETS} | floor) >= 0.05: {s:.4f} (text bootstrap 95% {lo:.4f}-{hi:.4f})")
    verdict = "PASS" if s <= 0.05 else "FAIL" if s >= 0.25 else "INCONCLUSIVE"
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()
