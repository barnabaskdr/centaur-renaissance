"""Boy-girl clustering in the US full counts: overdispersion and the stopping-rule-robust next-child test.
Builds each mother's own children under 18 (MOMLOC, STEPMOM 0), ordered oldest first; rules frozen in probe.md
beforehand. Writes only aggregates to out/.
Arguments: [EXTRACT_CSV [MAX_CHILD_AGE [shuffle]]]   (run from the probe folder; defaults: extract 1, under 18)"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "dl/usa_00001.csv.gz")
OUT = Path("out")
MAX_CHILD_AGE = int(sys.argv[2]) if len(sys.argv) > 2 else 17
SHUFFLE = len(sys.argv) > 3 and sys.argv[3] == "shuffle"  # sexes permuted within district: the regional-only null
MIN_SIBSHIP = 2
KILL_SIBSHIPS = 1_000_000
BOOT, SEED = 200, 20261124
FLAG_COLS = ["QSEX", "QAGE", "ENUMDIST", "COUNTYICP"]  # extracts 3 on; COUNTYICP replaces ENUMDIST before 1880


def families(src: Path = SRC, *, shuffle: bool = SHUFFLE, extra: tuple[str, ...] = ()) -> pl.DataFrame:
    """One row per child: mother id, birth order (oldest first), sex as 1 for a boy; mothers with tied ages dropped."""
    cols = ["SERIAL", "PERNUM", "MOMLOC", "STEPMOM", "SEX", "AGE", "STATEFIP", *extra]
    cols += [c for c in FLAG_COLS if c in pl.read_csv(src, n_rows=1).columns]
    people = pl.read_csv(src, columns=cols, schema_overrides=dict.fromkeys(cols, pl.Int64))
    kids = people.filter(
        (pl.col("MOMLOC") > 0)
        & (pl.col("STEPMOM") == 0)
        & (pl.col("AGE") <= MAX_CHILD_AGE)
        & pl.col("SEX").is_in([1, 2])
    )
    del people
    kids = kids.with_columns(
        mom=pl.col("SERIAL") * 1000 + pl.col("MOMLOC"),
        boy=(pl.col("SEX") == 1).cast(pl.Int8),
        ed=pl.col("STATEFIP") * 10**10 + pl.col(next((c for c in ("ENUMDIST", "COUNTYICP") if c in cols), "STATEFIP")),
        allocated=(pl.col("QSEX") + pl.col("QAGE") > 0) if "QSEX" in cols else pl.lit(False),
    ).select("mom", "AGE", "boy", "ed", "allocated", *extra)
    per = kids.group_by("mom").agg(n=pl.len(), ages=pl.col("AGE").n_unique(), alloc=pl.col("allocated").any())
    keep = per.filter((pl.col("n") >= MIN_SIBSHIP) & (pl.col("n") == pl.col("ages")))
    print(f"sibships with an IPUMS-allocated child sex or age, dropped: {keep['alloc'].sum():,}")
    multi = per.filter(pl.col("n") >= MIN_SIBSHIP)
    tied = multi.height - keep.height
    keep = keep.filter(~pl.col("alloc"))
    print(
        f"mothers with 2+ children aged {MAX_CHILD_AGE} or under: {multi.height:,}; dropped for a shared age: {tied:,}"
    )
    kids = kids.join(keep.select("mom", "n"), on="mom")
    if shuffle:
        kids = kids.sort("ed", "mom", "AGE").with_columns(pl.col("boy").shuffle(seed=SEED).over("ed"))
    kids = kids.sort(["mom", "AGE"], descending=[False, True])
    return kids.with_columns(order=pl.int_range(pl.len()).over("mom"))


def placebo(kids: pl.DataFrame) -> dict:
    """Sex correlation of the eldest child in each sibship with the next household's eldest in its district."""
    first = kids.filter(pl.col("order") == 0).sort("mom").select("ed", "boy")
    nxt = first.with_columns(nboy=pl.col("boy").shift(-1), ned=pl.col("ed").shift(-1)).filter(
        pl.col("ed") == pl.col("ned")
    )
    r = float(np.corrcoef(nxt["boy"].to_numpy(), nxt["nboy"].to_numpy())[0, 1])
    se = 1 / np.sqrt(nxt.height)
    return {"pairs": nxt.height, "r": r, "ci95": [r - 1.96 * se, r + 1.96 * se]}


def stats(n: np.ndarray, *, k: np.ndarray, w: np.ndarray, prev_n: np.ndarray, prev_k: np.ndarray, y: np.ndarray,
          cw: np.ndarray) -> dict:  # fmt: skip
    """Pooled boy share, moment intraclass correlation and the next-child slope under mother weights w."""
    p = (w * k).sum() / (w * n).sum()
    q = 1 - p
    rho = (w * ((k - n * p) ** 2 - n * p * q)).sum() / (w * n * (n - 1) * p * q).sum()
    x = prev_k / prev_n - 0.5
    xm, ym = (cw * x).sum() / cw.sum(), (cw * y).sum() / cw.sum()
    beta = (cw * (x - xm) * (y - ym)).sum() / (cw * (x - xm) ** 2).sum()
    after_boys = (cw * y * (prev_k == prev_n)).sum() / (cw * (prev_k == prev_n)).sum()
    after_girls = (cw * y * (prev_k == 0)).sum() / (cw * (prev_k == 0)).sum()
    return {"p_boy": p, "rho": rho, "beta": beta, "boy_after_all_boys": after_boys, "boy_after_all_girls": after_girls}


def main() -> None:
    """Print and write the sibship statistics, or the district-shuffled slope, for one extract and age cap."""
    kids = families()
    fam = kids.group_by("mom", maintain_order=True).agg(n=pl.first("n"), k=pl.col("boy").sum())
    n, k = fam["n"].to_numpy().astype(float), fam["k"].to_numpy().astype(float)
    later = kids.with_columns(
        prev_k=pl.col("boy").cum_sum().over("mom") - pl.col("boy"), prev_n=pl.col("order")
    ).filter(pl.col("order") >= 1)
    idx = fam.with_row_index("i").select("mom", "i")
    later = later.join(idx, on="mom")
    mi = later["i"].to_numpy()
    prev_n, prev_k = later["prev_n"].to_numpy().astype(float), later["prev_k"].to_numpy().astype(float)
    y = later["boy"].to_numpy().astype(float)
    has_ed = {"ENUMDIST", "COUNTYICP"} & set(pl.read_csv(SRC, n_rows=1).columns)
    print(f"sibships of 2+: {len(n):,} (kill line {KILL_SIBSHIPS:,}); children in them: {int(n.sum()):,}")
    point = stats(n, k=k, w=np.ones_like(n), prev_n=prev_n, prev_k=prev_k, y=y, cw=np.ones_like(y))
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(BOOT):
        w = rng.poisson(1.0, len(n)).astype(float)
        boots.append(stats(n, k=k, w=w, prev_n=prev_n, prev_k=prev_k, y=y, cw=w[mi]))
    ci = {key: [float(np.percentile([b[key] for b in boots], q)) for q in (2.5, 97.5)] for key in point}
    by_n = {int(s): {"mothers": int((n == s).sum()),
                     "dispersion": float(np.var(k[n == s]) / (s * point["p_boy"] * (1 - point["p_boy"])))}
            for s in range(2, 9) if (n == s).sum() > 1000}  # fmt: skip
    small = len(n) < KILL_SIBSHIPS
    null_holds = ci["beta"][0] <= 0 <= ci["beta"][1]
    res = {"sibships": len(n), "children": int(n.sum()), "point": point, "ci95": ci, "dispersion_by_size": by_n,
           "verdict": "stop" if small or null_holds else "continue"}  # fmt: skip
    if has_ed:
        res["neighbour_placebo"] = placebo(kids)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sibs_{SRC.name.split('.')[0]}_max{MAX_CHILD_AGE}{'_shuffled' if SHUFFLE else ''}.json").write_text(
        json.dumps(res, indent=1)
    )
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
