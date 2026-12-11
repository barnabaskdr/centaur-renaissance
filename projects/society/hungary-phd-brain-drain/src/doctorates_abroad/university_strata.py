"""Share abroad among Hungarian-trained doctorates, estimated per doctoral-university stratum and weighted by degrees.
The six text-searched universities are estimated from the identifier harvest plus the text search, the others from
the harvest alone; each stratum is band-reweighted, then the two are combined at the six's FIR share of doctorates.
Arguments: none   (from the probe folder; reads results/)"""

import json
import random
import re
from pathlib import Path

from doctorates_abroad.degree_shares import six_weight
from doctorates_abroad.missed_records import HEADLINE_CI, MIN_MISSED, MISSED
from doctorates_abroad.share_abroad import BANDS, DOCTORATE, NOT_YET, ROWS, latest_country
from doctorates_abroad.training_split import RESAMPLES, SEED, training, weighted

SIX = re.compile(r"semmelweis|e[öo]tv[öo]s lor[áa]nd|\belte\b|szeged|debrecen|p[ée]cs|budapest university of technology|"
                 r"budapesti m[űu]szaki|\bbme\b", re.I)  # fmt: skip

Person = tuple[int, bool]


def _doctorate(edu: list[dict]) -> tuple[int, bool] | None:
    docs = [
        (int(e["end"]), bool(SIX.search(e["org"] or "")))
        for e in edu
        if e["country"] == "HU" and DOCTORATE.search(e["role"]) and not NOT_YET.search(e["role"])
        and str(e["end"]).isdigit() and 1950 <= int(e["end"]) <= 2025
    ]  # fmt: skip
    if not docs:
        return None
    year = min(y for y, _ in docs)
    return year, any(six for y, six in docs if y == year)


def _strata(path: Path) -> tuple[list[Person], list[Person]]:
    six, rest = [], []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        doc = _doctorate(r["edu"])
        country = latest_country(r["emp"] or [])
        if doc is None or not 2000 <= doc[0] <= 2024 or country is None or training(r["edu"], year=doc[0]) != "HU":
            continue
        (six if doc[1] else rest).append((doc[0], country != "HU"))
    return six, rest


def _combined(*, six: list[Person], rest: list[Person], w: float) -> float:
    return w * weighted(six) + (1 - w) * weighted(rest)


def _resample(*, rng: random.Random, bands: list[list[Person]]) -> list[Person]:
    return [rng.choice(b) for b in bands for _ in b]


def _boot(*, six: list[Person], rest: list[Person], w: float) -> tuple[float, float]:
    rng = random.Random(SEED)
    s_bands, r_bands = ([[p for p in s if lo <= p[0] <= hi] for lo, hi in BANDS] for s in (six, rest))
    draws = sorted(
        _combined(six=_resample(rng=rng, bands=s_bands), rest=_resample(rng=rng, bands=r_bands), w=w)
        for _ in range(RESAMPLES)
    )
    return draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]


def main() -> None:
    """Print each stratum's share, the weighted estimate and the frozen reading."""
    w = six_weight()
    h_six, rest = _strata(ROWS)
    m_six, m_rest = _strata(MISSED)
    six = h_six + m_six
    print(f"missed records with a doctorate outside the six, left out: {len(m_rest)}")
    for name, s in (("six, harvest", h_six), ("six, missed", m_six), ("six, both", six), ("rest, harvest", rest)):
        bands = [sum(1 for y, _ in s if lo <= y <= hi) for lo, hi in BANDS]
        print(f"{name}: {len(s)} with an employer, bands {bands}, raw {sum(a for _, a in s) / len(s):.1%}", end="")
        print(f", reweighted {weighted(s):.1%}" if all(bands) else "")
    if (
        len(m_six) < MIN_MISSED
        or min(len(six), len(rest)) < MIN_MISSED
        or not all(any(lo <= y <= hi for y, _ in s) for s in (six, rest) for lo, hi in BANDS)
    ):
        print("VOID: a stratum is under the minimum or has an empty band")
        return
    est, (lo, hi) = _combined(six=six, rest=rest, w=w), _boot(six=six, rest=rest, w=w)
    print(f"harvest only, same weights: {_combined(six=h_six, rest=rest, w=w):.1%}")
    print(f"weighted estimate at {w:.3f}: {est:.1%} ({lo:.1%}–{hi:.1%})")
    holds = HEADLINE_CI[0] <= est <= HEADLINE_CI[1]
    print(f"estimate within the headline interval: {'HOLDS' if holds else 'REVISED'}")


if __name__ == "__main__":
    main()
