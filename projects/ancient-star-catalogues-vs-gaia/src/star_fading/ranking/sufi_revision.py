"""Measure how often al-Sufi revised Ptolemy's most over-bright magnitudes, in Protte and Hoffmann's edition, to judge
whether his magnitude 1 for θ Eridani is an observation or a copy; rules frozen in probe.md."""

from scipy.stats import beta

from star_fading.ranking.catalogue_outliers import THETA_ERI, table
from star_fading.ranking.four_group_repeats import GROUPS, fit, top

HAFEZ_READ = {"23123", "104459", "15197", "27628", "46651", "104738", "105854"}
LINE = 0.5


def magnitudes(*, name: str, col: str) -> dict[str, int]:
    """Return one integer magnitude per Hipparcos number, dropping stars listed more than once."""
    rows = [(r["HIP"], r[col]) for r in table(f"protte/{name}") if r["HIP"] and r[col] in list("123456")]
    seen = [h for h, _ in rows]
    return {h: int(m) for h, m in rows if seen.count(h) == 1}


def interval(*, k: int, n: int) -> tuple[float, float]:
    """Return the 95% Clopper–Pearson interval for k of n."""
    low = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    high = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(low), float(high)


def main() -> None:
    """Print al-Sufi's revision share on Ptolemy's flagged stars and θ Eridani's two magnitudes."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    flagged = top(*fit(spec=GROUPS["almagest"][0], colour=colour)) - {THETA_ERI}
    ptolemy, sufi = magnitudes(name="ptolemy", col="mP"), magnitudes(name="sufi", col="mS")
    shared = sorted(set(ptolemy) & set(sufi))
    same = sum(ptolemy[h] == sufi[h] for h in shared)
    print(f"shared stars {len(shared)}; al-Sufi equals Ptolemy on {same} ({same / len(shared):.2f})")
    print(f"theta Eri: Ptolemy {ptolemy.get(THETA_ERI)}, al-Sufi {sufi.get(THETA_ERI)}")
    for label, stars in (("unread", flagged - HAFEZ_READ), ("all", flagged)):
        both = sorted(h for h in stars if h in ptolemy and h in sufi)
        revised = [h for h in both if sufi[h] > ptolemy[h]]
        low, high = interval(k=len(revised), n=len(both))
        verdict = "observation" if both and len(revised) / len(both) >= LINE else "not independent"
        detail = {h: (ptolemy[h], sufi[h]) for h in both}
        print(
            f"{label}: {len(revised)} of {len(both)} revised fainter, 95% CI {low:.2f}-{high:.2f}; {verdict}; {detail}"
        )


if __name__ == "__main__":
    main()
