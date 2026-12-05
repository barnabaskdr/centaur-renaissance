"""Detection bound of the held-out null and sizing of a forward test (probe.md, "Bound and live test"): the one-sided
95% upper limit on the R1+q gap per stratum, the smallest gap each stratum had 80% power to pass, and the M7+ rate
that sets how long a forward test takes to reach each size. Reads out/e_heldout.log and data/usgs_m7_heldout.csv.
Arguments: none   (from the probe folder; writes out/f_bound.log)"""

import csv
import datetime as dt
import re
from math import comb, sqrt
from pathlib import Path

LINE = re.compile(r"^R1\+q +(\d+)/(\d+) = [0-9.]+ +controls ([0-9.]+) \(n=(\d+)\)", re.M)
P_BAR, GAP_BAR, POWER = 0.01, 0.10, 0.80
Z95 = 1.6449  # one-sided 95%
HOURLY = (dt.date(2014, 10, 19), dt.date(2022, 12, 31))
SIZES = (30, 45, 60, 90, 120)


def _tail(hits: int, *, n: int, p: float) -> float:
    return sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(hits, n + 1))


def _wilson(k: int, *, n: int) -> tuple[float, float]:
    p, d = k / n, 1 + Z95**2 / n
    mid, half = (p + Z95**2 / (2 * n)) / d, Z95 * sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / d
    return mid - half, mid + half


def _upper_gap(k1: int, *, n1: int, p0: float, n0: int) -> float:
    p1, k0 = k1 / n1, round(p0 * n0)
    _, u1 = _wilson(k=k1, n=n1)
    l0, _ = _wilson(k=k0, n=n0)
    return p1 - k0 / n0 + sqrt((u1 - p1) ** 2 + (k0 / n0 - l0) ** 2)


def _need(n: int, *, p0: float) -> int:
    return min(k for k in range(n + 1) if _tail(hits=k, n=n, p=p0) < P_BAR and k / n - p0 >= GAP_BAR)


def _power(n: int, *, p0: float, gap: float) -> float:
    return _tail(hits=_need(n=n, p0=p0), n=n, p=min(p0 + gap, 1.0))


def _min_gap(n: int, *, p0: float) -> float:
    return next(g / 1000 for g in range(0, 1000, 5) if _power(n=n, p0=p0, gap=g / 1000) >= POWER)


def main() -> None:
    """Write the bounds and the forward-test sizing."""
    rows = [(int(a), int(b), float(c), int(d)) for a, b, c, d in LINE.findall(Path("out/e_heldout.log").read_text())]
    lines = []
    for name, (k, n, p0, n0) in zip(("hourly", "2-hourly"), rows[:2], strict=True):
        lines.append(
            f"{name}: R1+q {k}/{n} against controls {p0:.3f} (n={n0}); one-sided 95% upper limit on the gap "
            f"{_upper_gap(k1=k, n1=n, p0=p0, n0=n0):+.3f}; smallest gap with {POWER:.0%} power to pass "
            f"{_min_gap(n=n, p0=p0):+.3f}"
        )
    with Path("data/usgs_m7_heldout.csv").open() as src:
        days = [dt.date.fromisoformat(r["time"][:10]) for r in csv.DictReader(src)]
    years = ((HOURLY[1] - HOURLY[0]).days + 1) / 365.25
    rate = sum(HOURLY[0] <= d <= HOURLY[1] for d in days) / years
    lines.append(f"M7+ rate {HOURLY[0]}..{HOURLY[1]}: {rate:.1f} a year")
    p0 = rows[0][2]
    for n in SIZES:
        lines.append(
            f"forward test of {n} events: about {n / rate:.1f} years; firing needed {_need(n=n, p0=p0)}/{n}; power "
            f"{_power(n=n, p0=p0, gap=0.10):.2f} at +0.10, {_power(n=n, p0=p0, gap=0.20):.2f} at +0.20, "
            f"{_power(n=n, p0=p0, gap=0.30):.2f} at +0.30"
        )
    Path("out/f_bound.log").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
