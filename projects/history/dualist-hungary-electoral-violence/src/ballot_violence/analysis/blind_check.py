"""Run probe.md's frozen R15: a blind hand check of 40 county-paper rows against the model's codes.

`draw` writes the seeded stratified sample, blind (no class or paraphrase), and its key; `score` reads the hand codes,
prints Cohen's kappa and the design-based supervised learning (Egami et al. 2023) class shares over the whole frame.
"""

import csv
import math
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "out"
SEED, CLASSES = 20261208, ("calm", "incident", "none")
TAKE = {"calm": 20, "incident": 10, "none": 10}
KAPPA_PASS, KAPPA_FAIL, CALM_PASS = 0.6, 0.4, 16
BLIND = ("id", "year", "county", "district", "paper", "issue_date", "page")


def _frame() -> list[dict]:
    rows = []
    for year in (1896, 1905):
        for i, r in enumerate(csv.DictReader((OUT / f"county_{year}.tsv").open(), delimiter="\t")):
            if r["paper"]:
                rows.append({**r, "year": str(year), "id": f"{year}-{i:03d}"})
    return rows


def draw() -> None:
    """Write the blind sample and its key under out/."""
    frame, rng = _frame(), random.Random(SEED)
    picked = []
    for c in CLASSES:
        picked += rng.sample([r for r in frame if r["class"] == c], k=TAKE[c])
    rng.shuffle(picked)
    with (OUT / "r15_sample.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BLIND, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    with (OUT / "r15_key.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "class"], delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    print(f"frame {len(frame)} rows; drawn {len(picked)}: {TAKE}")


def _kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in CLASSES)
    return (po - pe) / (1 - pe)


def score(*, gold_path: Path) -> None:
    """Print kappa, calm confirmations and DSL-corrected class shares from the hand codes."""
    gold = {r["id"]: r["class"] for r in csv.DictReader(gold_path.open()) if r["class"] in CLASSES}
    frame = _frame()
    pi = {c: TAKE[c] / sum(r["class"] == c for r in frame) for c in CLASSES}
    pairs = [(r["class"], gold[r["id"]]) for r in frame if r["id"] in gold]
    if len(pairs) != sum(TAKE.values()):
        raise SystemExit(f"{len(pairs)} hand codes, expected {sum(TAKE.values())}")
    k = _kappa(pairs)
    calm_ok = sum(m == "calm" and g == "calm" for m, g in pairs)
    verdict = "pass" if k >= KAPPA_PASS and calm_ok >= CALM_PASS else "fail" if k < KAPPA_FAIL else "inconclusive"
    print(f"kappa {k:.3f}; model calm confirmed {calm_ok} of {TAKE['calm']}; verdict {verdict}")
    for c in CLASSES:
        terms = []
        for r in frame:
            yhat = float(r["class"] == c)
            corr = (float(gold[r["id"]] == c) - yhat) / pi[r["class"]] if r["id"] in gold else 0.0
            terms.append(yhat + corr)
        n, mean = len(terms), sum(terms) / len(terms)
        se = math.sqrt(sum((t - mean) ** 2 for t in terms) / (n - 1) / n)
        raw = sum(r["class"] == c for r in frame) / n
        print(f"{c}: model share {raw:.3f}; DSL {mean:.3f} (95% {mean - 1.96 * se:.3f} to {mean + 1.96 * se:.3f})")


if __name__ == "__main__":
    if sys.argv[1:2] == ["draw"]:
        draw()
    else:
        score(gold_path=Path(sys.argv[2]))
