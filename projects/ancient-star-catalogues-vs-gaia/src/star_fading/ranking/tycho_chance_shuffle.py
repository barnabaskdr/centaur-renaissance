"""Count stars flagged in Tycho and in Ptolemy or Ulugh Beg after a position-offset cut, against 10,000 shuffles of
Tycho's residuals; rules are frozen in probe.md."""

import numpy as np

from star_fading.ranking.catalogue_outliers import CATALOGUES, QUALIFIER, TOP_SHARE, table

MAX_OFFSET = {"ptolemy": ("dist", 60.0), "ulughbeg": ("dist", 60.0), "tycho": ("Delta", 10.0)}
TRIALS = 10_000


def residuals(cat: str, *, colour: dict[str, float]) -> tuple[list[str], np.ndarray, set[str]]:
    """Return a catalogue's fitted stars, their residuals and the stars inside its position-offset cut."""
    name, mag, qual = CATALOGUES[cat]
    col, limit = MAX_OFFSET[cat]
    hip, y, v, bv, near = [], [], [], [], set()
    for r in table(name):
        if r["I"] not in ("1", "2") or r["HIP"] not in colour or r[mag] not in "123456" or not r["Vmag"]:
            continue
        hip.append(r["HIP"])
        y.append(int(r[mag]) + (QUALIFIER.get(r[qual], 0.0) if qual else 0.0))
        v.append(float(r["Vmag"]))
        bv.append(colour[r["HIP"]])
        if r[col] and float(r[col]) <= limit:
            near.add(r["HIP"])
    design = np.column_stack([np.ones(len(y)), v, bv])
    coef, *_ = np.linalg.lstsq(design, np.array(y), rcond=None)
    return hip, np.array(y) - design @ coef, near


def flagged(hip: list[str], resid: np.ndarray, near: set[str]) -> set[str]:
    """Return the top-share most negative residuals that pass the offset cut."""
    cut = int(np.ceil(TOP_SHARE * len(hip)))
    return {hip[k] for k in np.argsort(resid)[:cut]} & near


def main() -> None:
    """Print the Tycho repeats after the offset cut and their shuffle p-value."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    fits = {cat: residuals(cat=cat, colour=colour) for cat in CATALOGUES}
    older = flagged(*fits["ptolemy"]) | flagged(*fits["ulughbeg"])
    hip, resid, near = fits["tycho"]
    observed = flagged(hip=hip, resid=resid, near=near) & older
    rng = np.random.default_rng(seed=0)
    null = np.array([len(flagged(hip=hip, resid=rng.permutation(resid), near=near) & older) for _ in range(TRIALS)])
    p = (np.sum(null >= len(observed)) + 1) / (TRIALS + 1)
    print(f"older flags after cut: {sorted(older)}")
    print(f"repeats in Tycho: {len(observed)} {sorted(observed)}; shuffled mean {null.mean():.2f}; p = {p:.4f}")


if __name__ == "__main__":
    main()
