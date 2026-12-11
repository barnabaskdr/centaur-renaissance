"""Apply the frozen EU-scope test on Park et al. 2011 Table 4 (probe.md, third widening) and print the verdicts.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.eu.eu_park_2011_test
"""

from gmo_ban.eu.eu_break_even import _mean, ay

# Park Table 4: gross-margin change EUR/ha, affected share low and high.
PARK = {"FR": (114, 0.10, 0.25), "IT": (97, 0.30, 0.80), "DE": (86, 0.17, 0.28), "PL": (90, 0.20, 0.50),
        "AT": (97, 0.50, 0.70), "HU": (97, 0.05, 0.10), "BG": (97, 0.10, 0.15)}  # fmt: skip
G_LOW, G_HIGH = 0.0, 9.3


def _area_yield(geo: str) -> tuple[float, float]:
    area, y = _mean(ay, geo=geo, what="AR_THS_HA"), _mean(ay, geo=geo, what="YLD_HUMD_EU_T_HA")
    if area is None or y is None:
        raise SystemExit(f"no 2020–24 maize area or yield for {geo}")
    return area, y


def _forgone(m: float, *, share: float, g: float, area_kha: float, y: float) -> float:
    return (m - g * y) * share * area_kha * 1000 / 1e6


tot_p = tot_o = 0.0
for geo, (m, lo, hi) in PARK.items():
    area, y = _area_yield(geo)
    pess, opt = _forgone(m, share=lo, g=G_HIGH, area_kha=area, y=y), _forgone(m, share=hi, g=G_LOW, area_kha=area, y=y)
    tot_p, tot_o = tot_p + pess, tot_o + opt
    verdict = "net benefit" if pess > 0 else "no net benefit" if opt < 0 else "inconclusive"
    print(f"{geo}: {area:.0f} kha, Y {y:.2f}; forgone {pess:.1f} to {opt:.1f} M EUR/yr; {verdict}")
print(f"Seven together: {tot_p:.1f} to {tot_o:.1f} M EUR/yr")
hu_a, hu_y = _area_yield("HU")
print(
    f"HU at this record's 0.40 share (outside the verdict): "
    f"{_forgone(97, share=0.40, g=1.3, area_kha=hu_a, y=hu_y):.1f} M EUR/yr"
)
