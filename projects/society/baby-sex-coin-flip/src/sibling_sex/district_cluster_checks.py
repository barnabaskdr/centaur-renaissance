"""Post-hoc checks the 2026-11-29 cold read asked for, on sibship_clustering's sibships with every child 12 or under.
Per census: records-to-sibships flow, a district-cluster bootstrap of the slope and the ICC, the neighbour placebo on
real and shuffled sexes; with CHBORN, mothers with no dead children. Writes referee_<extract>.json to the results.
Arguments: EXTRACT_CSV 12   (run from the probe folder)"""

import json

import numpy as np
import polars as pl

from sibling_sex.sibship_clustering import BOOT, OUT, SEED, SRC, families, placebo, stats

FERTILITY = ("CHBORN", "CHSURV")  # both coded count + 1, 0 not asked: in 1900, CHSURV 2 (one alive) is the mode


def _arrays(kids: pl.DataFrame) -> dict:
    fam = kids.group_by("mom", maintain_order=True).agg(n=pl.first("n"), k=pl.col("boy").sum(), ed=pl.first("ed"))
    later = kids.with_columns(prev_k=pl.col("boy").cum_sum().over("mom") - pl.col("boy"), prev_n=pl.col("order"))
    later = later.filter(pl.col("order") >= 1).join(fam.with_row_index("i").select("mom", "i"), on="mom")
    f = lambda c: later[c].to_numpy().astype(float)  # noqa: E731 - a local column reader
    return {"n": fam["n"].to_numpy().astype(float), "k": fam["k"].to_numpy().astype(float),
            "ed": fam["ed"].to_numpy(), "mi": later["i"].to_numpy(), "prev_n": f("prev_n"), "prev_k": f("prev_k"),
            "y": f("boy")}  # fmt: skip


def _fit(a: dict, *, w: np.ndarray) -> dict:
    return stats(a["n"], k=a["k"], w=w, prev_n=a["prev_n"], prev_k=a["prev_k"], y=a["y"], cw=w[a["mi"]])


def _cluster(a: dict) -> dict:
    _, di = np.unique(a["ed"], return_inverse=True)
    rng, boots = np.random.default_rng(SEED), []
    for _ in range(BOOT):
        boots.append(_fit(a, w=rng.poisson(1.0, di.max() + 1).astype(float)[di]))
    point = _fit(a, w=np.ones_like(a["n"]))
    return {
        k: [point[k], *(float(np.percentile([b[k] for b in boots], q)) for q in (2.5, 97.5))] for k in ("beta", "rho")
    }


def _flow() -> dict:
    cols = ["MOMLOC", "STEPMOM", "SEX", "AGE"]
    p = pl.read_csv(SRC, columns=cols, schema_overrides=dict.fromkeys(cols, pl.Int64))
    linked = p.filter(pl.col("MOMLOC") > 0)
    own = linked.filter(pl.col("STEPMOM") == 0)
    young = own.filter(pl.col("AGE") <= 12)
    return {"records": p.height, "mother_linked": linked.height, "own_child": own.height,
            "age_12_or_under": young.height, "sex_known": young.filter(pl.col("SEX").is_in([1, 2])).height}  # fmt: skip


def _mothers() -> pl.DataFrame:
    cols = ["SERIAL", "PERNUM", *FERTILITY]
    p = pl.read_csv(SRC, columns=cols, schema_overrides=dict.fromkeys(cols, pl.Int64))
    return p.filter(pl.col("CHBORN") >= 2).select(mom=pl.col("SERIAL") * 1000 + pl.col("PERNUM"), born=pl.col("CHBORN"),
                                                    surv=pl.col("CHSURV"))  # fmt: skip


def main() -> None:
    """Write one census's flow, district-cluster intervals and placebos as referee_<extract>.json."""
    fertility = all(c in pl.read_csv(SRC, n_rows=1).columns for c in FERTILITY)
    res: dict = {"flow": _flow()}
    kids = families()
    a = _arrays(kids)
    res["sibships"], res["children"] = len(a["n"]), int(a["n"].sum())
    res["cluster_ci95"] = _cluster(a)
    res["placebo_real"] = placebo(kids)
    shuffled = families(shuffle=True)
    res["placebo_shuffled"] = placebo(shuffled)
    if fertility:
        mom = kids.select("mom").unique().join(_mothers(), on="mom")
        none_dead = mom.filter(pl.col("born") == pl.col("surv"))
        b = _arrays(kids.join(none_dead.select("mom"), on="mom"))
        res["no_dead_children"] = {"sibships": len(b["n"]), "cluster_ci95": _cluster(b),
                                   "mothers_with_chborn": mom.height}  # fmt: skip
    out = OUT / f"referee_{SRC.name.split('.')[0]}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
