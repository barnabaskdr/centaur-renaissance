"""Print θ Eridani's offset from its identified star in each catalogue, how far south each reaches and which southern
leads it holds, logged to out/reach.log."""

from star_fading.ranking.catalogue_outliers import table

THETA_ERI = "13847"
SOUTH_LEADS = {"104738": "PsA 14", "105854": "PsA 15", "27628": "β Columbae", "46651": "ψ Velorum"}
# catalogue file: (offset column, declination column)
CATALOGUES = {
    "ptolema": ("dist", "_DE.icrs"),
    "ulughbeg": ("dist", "_DE.icrs"),
    "Tycho-Brahe": ("Delta", "_DE.icrs"),
    "hevelius": ("Delta", "_DE.icrs"),
    "wilhiv": ("Delta", "_DE"),
}


def _deg(text: str) -> float:
    parts = [float(x) for x in text.lstrip("+-").split()] + [0.0, 0.0]
    return (-1 if text.startswith("-") else 1) * (parts[0] + parts[1] / 60 + parts[2] / 3600)


def main() -> None:
    """Print θ Eridani's offsets, each catalogue's southern reach and the leads it holds."""
    for name, (offset, dec) in CATALOGUES.items():
        rows = table(name)
        south = min(_deg(text=r[dec]) for r in rows if r[dec])
        theta = [r[offset] for r in rows if r["HIP"] == THETA_ERI]
        held = sorted(SOUTH_LEADS[r["HIP"]] for r in rows if r["HIP"] in SOUTH_LEADS)
        print(
            f"{name}: southernmost star at dec {south:.0f}°; θ Eridani offset {theta or 'absent'}′; southern leads {held}"
        )


if __name__ == "__main__":
    main()
