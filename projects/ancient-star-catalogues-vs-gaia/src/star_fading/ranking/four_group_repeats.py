"""Count stars flagged brighter-then in two or more of four independent catalogue groups (Almagest, Tycho, Hevelius,
Wilhelm IV) against 10,000 shuffles; rules are frozen in probe.md."""

import numpy as np

from star_fading.ranking.catalogue_outliers import QUALIFIER, TOP_SHARE, table

# group: [(file, magnitude, qualifier or None, accepted identification flags, offset column, max offset ′)]
GROUPS = {
    "almagest": [("ptolema", "VP", "q_VP", "12", "dist", 60.0), ("ulughbeg", "VU", "q_VU", "12", "dist", 60.0)],
    "tycho": [("Tycho-Brahe", "VB", None, "12", "Delta", 10.0)],
    "hevelius": [("hevelius", "VH", None, "1", "Delta", 10.0)],
    "wilhelm": [("wilhiv", "VW", None, "1", "Deltac", 10.0)],
}
SHUFFLED = ("tycho", "hevelius", "wilhelm")
TRIALS = 10_000


def fit(spec: tuple, colour: dict[str, float]) -> tuple[list[str], np.ndarray, set[str]]:
    """Return a catalogue's fitted stars, residuals on Hipparcos V and B−V, and the stars inside its offset cut."""
    name, mag, qual, flags, col, limit = spec
    hip, y, v, bv, near = [], [], [], [], set()
    for r in table(name):
        if r["I"] not in flags or r["HIP"] not in colour or r[mag] not in list("123456") or not r["Vmag"]:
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


def top(hip: list[str], resid: np.ndarray, near: set[str]) -> set[str]:
    """Return the top-share most negative residuals that pass the offset cut."""
    return {hip[k] for k in np.argsort(resid)[: int(np.ceil(TOP_SHARE * len(hip)))]} & near


def repeats(flags: dict[str, set[str]]) -> set[str]:
    """Return stars flagged in two or more groups."""
    seen = [h for group in flags.values() for h in group]
    return {h for h in seen if seen.count(h) > 1}


def main() -> None:
    """Print the stars flagged in two or more groups and their shuffle p-value."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    fits = {g: [fit(spec=s, colour=colour) for s in specs] for g, specs in GROUPS.items()}
    flags = {g: set().union(*(top(*f) for f in fs)) for g, fs in fits.items()}
    for g, fs in fits.items():
        print(f"{g}: {[len(f[0]) for f in fs]} stars fitted; flagged {sorted(flags[g])}")
    observed = repeats(flags)
    rng = np.random.default_rng(seed=0)
    null = []
    for _ in range(TRIALS):
        shuffled = dict(flags)
        for g in SHUFFLED:
            hip, resid, near = fits[g][0]
            shuffled[g] = top(hip=hip, resid=rng.permutation(resid), near=near)
        null.append(len(repeats(shuffled)))
    null = np.array(null)
    p = (np.sum(null >= len(observed)) + 1) / (TRIALS + 1)
    detail = {h: [g for g in flags if h in flags[g]] for h in sorted(observed)}
    print(f"repeats: {len(observed)} {detail}; shuffled mean {null.mean():.2f}; p = {p:.4f}")


if __name__ == "__main__":
    main()
