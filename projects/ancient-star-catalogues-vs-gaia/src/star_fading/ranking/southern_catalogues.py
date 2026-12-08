"""Fit de Houtman's 1603 and Halley's 1678 southern catalogues as four_group_repeats.py fits the northern ones, report
θ Eridani and the southern leads, and test repeats with the Almagest by shuffles; rules frozen in probe.md."""

import numpy as np

from star_fading.ranking.catalogue_outliers import THETA_ERI, table
from star_fading.ranking.four_group_repeats import GROUPS, fit, repeats, top

SOUTH = {"houtman": ("houtman", "Vf", None, "12", "Del", 10.0), "halley": ("halley", "VE", None, "12", "Del", 10.0)}
LEADS = {"13847": "theta Eri", "27628": "beta Col", "46651": "psi Vel", "104738": "PsA 14", "105854": "PsA 15"}
MAGS = {f"{m:.1f}" for m in np.arange(1.0, 6.01, 0.5)} | set("123456")
TRIALS = 10_000


def south_fit(*, spec: tuple, colour: dict[str, float]) -> tuple[list[str], np.ndarray, set[str]]:
    """Return a southern catalogue's fitted stars, residuals and in-cut stars, keeping Halley's half magnitudes."""
    name, mag, _, flags, col, limit = spec
    hip, y, v, bv, near = [], [], [], [], set()
    for r in table(name):
        if r["I"] not in flags or r["HIP"] not in colour or r[mag] not in MAGS or not r["Vmag"]:
            continue
        hip.append(r["HIP"])
        y.append(float(r[mag]))
        v.append(float(r["Vmag"]))
        bv.append(colour[r["HIP"]])
        if r[col] and float(r[col]) <= limit:
            near.add(r["HIP"])
    design = np.column_stack([np.ones(len(y)), v, bv])
    coef, *_ = np.linalg.lstsq(design, np.array(y), rcond=None)
    print(f"{name}: {len(y)} stars, slope {coef[1]:.2f} per V mag, colour {coef[2]:.2f}")
    return hip, np.array(y) - design @ coef, near


def main() -> None:
    """Print each southern fit, its flags, the leads' standardised residuals and the repeat p-value."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    fits = {g: south_fit(spec=s, colour=colour) for g, s in SOUTH.items()}
    almagest = set().union(*(top(*fit(spec=s, colour=colour)) for s in GROUPS["almagest"]))
    flags = {"almagest": almagest} | {g: top(*f) for g, f in fits.items()}
    for g, (hip, resid, near) in fits.items():
        sd = resid.std()
        order = list(np.argsort(resid))
        print(f"{g}: residual sd {sd:.2f}; flagged {sorted(flags[g])}")
        for h, label in LEADS.items():
            if h in hip:
                k = hip.index(h)
                cut = "in cut" if h in near else "outside cut"
                print(f"  {label} HIP {h}: {resid[k] / sd:+.2f} sd, rank {order.index(k) + 1} of {len(hip)}, {cut}")
            else:
                print(f"  {label} HIP {h}: not fitted")
    observed = repeats(flags)
    rng = np.random.default_rng(seed=0)
    null = []
    for _ in range(TRIALS):
        shuffled = {"almagest": almagest}
        for g, (hip, resid, near) in fits.items():
            shuffled[g] = top(hip=hip, resid=rng.permutation(resid), near=near)
        null.append(len(repeats(shuffled)))
    null = np.array(null)
    p = (np.sum(null >= len(observed)) + 1) / (TRIALS + 1)
    detail = {h: [g for g in flags if h in flags[g]] for h in sorted(observed)}
    print(f"theta Eri control HIP {THETA_ERI} in almagest flags: {THETA_ERI in almagest}")
    print(f"repeats: {len(observed)} {detail}; shuffled mean {null.mean():.2f}; p = {p:.4f}")


if __name__ == "__main__":
    main()
