"""Rank stars in the Ptolemy, Ulugh Beg and Tycho catalogues by how much brighter the catalogue made them than
Hipparcos V and B−V predict; rules are frozen in probe.md."""

from pathlib import Path

import numpy as np

CATALOGUES = {
    "ptolemy": ("ptolema", "VP", "q_VP"),
    "ulughbeg": ("ulughbeg", "VU", "q_VU"),
    "tycho": ("Tycho-Brahe", "VB", None),
}
QUALIFIER = {"b": -1 / 3, "f": 1 / 3}
TOP_SHARE = 0.02
THETA_ERI = "13847"


def table(name: str) -> list[dict[str, str]]:
    """Rows of a VizieR asu-tsv file, skipping its comment, unit and rule lines."""
    lines = [
        line.rstrip("\n").split("\t")
        for line in Path(f"dl/{name}.tsv").open()
        if line.strip() and not line.startswith("#")
    ]
    head = [h.strip() for h in lines[0]]
    return [dict(zip(head, (v.strip() for v in row), strict=False)) for row in lines[3:]]


def main() -> None:
    """Print each catalogue's fit and its top-2% brighter-then stars."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    flagged: dict[str, list[str]] = {}
    for cat, (name, mag, qual) in CATALOGUES.items():
        rows = []
        for r in table(name):
            if r["I"] not in ("1", "2") or r["HIP"] not in colour or r[mag] not in "123456" or not r["Vmag"]:
                continue
            m = int(r[mag]) + (QUALIFIER.get(r[qual], 0.0) if qual else 0.0)
            rows.append((r["HIP"], m, float(r["Vmag"]), colour[r["HIP"]]))
        hip = [x[0] for x in rows]
        y = np.array([x[1] for x in rows])
        design = np.column_stack([np.ones(len(rows)), [x[2] for x in rows], [x[3] for x in rows]])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ coef
        sd = resid.std()
        order = np.argsort(resid)  # most negative: catalogue brighter than now predicts
        cut = int(np.ceil(TOP_SHARE * len(rows)))
        print(
            f"\n{cat}: {len(rows)} stars; m = {coef[0]:.2f} + {coef[1]:.2f} V + {coef[2]:.2f} (B−V); residual sd {sd:.2f}"
        )
        print(f"  top {TOP_SHARE:.0%} ({cut}) brighter-then outliers: HIP, catalogue mag, V, B−V, residual/sd")
        for k in order[:cut]:
            h = hip[k]
            flagged.setdefault(h, []).append(cat)
            print(f"  {h:>6}  {y[k]:4.2f}  {rows[k][2]:4.2f}  {rows[k][3]:+.2f}  {resid[k] / sd:+.2f}")
        if THETA_ERI in hip:
            rank = int(np.where(order == hip.index(THETA_ERI))[0][0]) + 1
            print(f"  θ Eridani (HIP {THETA_ERI}) rank {rank} of {len(rows)}; in top {TOP_SHARE:.0%}: {rank <= cut}")
    multi = sorted(h for h, cats in flagged.items() if len(cats) > 1)
    print(f"\nflagged in more than one catalogue: {[(h, flagged[h]) for h in multi]}")


if __name__ == "__main__":
    main()
