"""Round #393: technical plaintext against the unsolved word shape: mean length, 1-2 rune share and sentence-initial D,
whole corpus and windows of the unsolved word count, for local man pages and Perl PODs, held prose as the control.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.technical_plaintext
"""

import os
import re
import sys
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods.unit_start_word_length import d, latin_units, rune_units

REPS, WINDOWS, WORDS = 2000, 500, 2928
MAN = Path("/usr/share/man")
POD = Path("/System/Library/Perl")


def man_text(path: Path) -> str:
    """Roff source with request lines dropped, macro arguments kept and escapes removed."""
    t = path.read_text(encoding="utf-8", errors="ignore")
    t = re.sub(
        r"(?m)^[.']\s*(\\\"|TH|de|if|ie|el|ds|nr|tr|so|ad|na|hy|nh|in|ta|ti|sp|br|PD|TP|IP|PP|LP|P|RS|RE).*$", "", t
    )
    t = re.sub(r"(?m)^[.'][A-Za-z]{1,2}\s", " ", t)
    return re.sub(r"\\f.|\\-|\\&|\\\(..|\\[a-z]", " ", t)


def pod_text(path: Path) -> str:
    """POD with command lines' keywords, verbatim blocks and formatting codes' letters dropped."""
    t = path.read_text(encoding="utf-8", errors="ignore")
    t = re.sub(r"(?m)^=\w+\s?", " ", t)
    t = re.sub(r"(?m)^[ \t].*$", "", t)
    return re.sub(r"[A-Z]<", " ", t)


def stats(units: list[list[int]]) -> tuple[float, float, float]:
    """Return the mean length, short share and sentence-initial difference."""
    ns = np.array([n for u in units for n in u])
    return float(ns.mean()), float((ns <= 2).mean()), d(units=units)


def windows(units: list[list[int]], rng: np.random.Generator) -> list[tuple[float, float, float]]:
    """Return the statistics of windows of the unsolved word count."""
    sizes = np.cumsum([len(u) for u in units])
    out = []
    for _ in range(WINDOWS):
        at = int(rng.integers(0, np.searchsorted(sizes, sizes[-1] - WORDS)))
        end = int(np.searchsorted(sizes, sizes[at] + WORDS))
        out.append(stats(units[at : end + 1]))
    return out


def main() -> None:
    """Test man pages and Perl PODs against the unsolved word shape with prose as control."""
    rng = np.random.default_rng(393)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    point = stats(real)
    boot = np.array([stats([real[j] for j in rng.integers(0, len(real), len(real))]) for _ in range(REPS)])
    lo, hi = np.quantile(boot, [0.005, 0.995], axis=0)
    print(f"python {sys.version.split()[0]}; real {np.round(point, 3)}; low {np.round(lo, 3)}; high {np.round(hi, 3)}")

    def inside(v: tuple[float, float, float]) -> bool:
        return bool(np.all(lo <= np.array(v)) and np.all(np.array(v) <= hi))

    prose = {
        p.stem: p.read_text(encoding="utf-8", errors="ignore") for p in sorted((lp.RAW / "gutenberg").glob("pg*.txt"))
    }
    corpora = {k: latin_units(v) for k, v in prose.items() if len(v) > 500_000}
    for name, units in corpora.items():
        v = stats(units)
        share = float(np.mean([inside(w) for w in windows(units, rng)]))
        print(f"prose {name}: {np.round(v, 3)} inside {inside(v)}; windows inside {share:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    tech = {
        "man": "\n".join(man_text(p) for p in sorted(MAN.rglob("*.[1-9]")) if p.is_file()),
        "pod": "\n".join(pod_text(p) for p in sorted(POD.rglob("*.pod"))),
    }
    for name, text in tech.items():
        units = latin_units(text)
        v = stats(units)
        share = float(np.mean([inside(w) for w in windows(units, rng)]))
        print(
            f"{name}: words {sum(map(len, units))}; {np.round(v, 3)} inside {inside(v)}; windows inside {share:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
