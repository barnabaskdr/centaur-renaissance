"""Run the frozen linked_sex build on inputs cut to the rows it can use, with polars' column list de-duplicated.
Every output and print of build() and families() comes from mothers with MIN_SIBSHIP+ qualifying children, their links
and those links' 1910 rows, so the cut changes none; whole files peaked over memguard's kill line (7 and 14 GB).
PERNUM is passed twice, which polars refuses."""

from pathlib import Path
from typing import Any

import polars as pl

from sibling_sex import linked_sex
from sibling_sex import sibship_clustering as sc

COLS_1900 = [*linked_sex.CHILD_COLS, "HISTID"]
CHILDREN, CUT_1900, CUT_LINKS, CUT_1910 = (
    Path("work") / f for f in ("children_1900.csv", "sibships_1900.csv", "links_cut.parquet", "sex_1910.csv")
)


class _Polars:
    def __getattr__(self, name: str) -> object:
        return getattr(pl, name)

    @staticmethod
    def read_csv(source: Any, *, columns: list[str] | None = None, **kwargs: Any) -> pl.DataFrame:
        """Read a CSV as polars does, each requested column once."""
        return pl.read_csv(source, columns=list(dict.fromkeys(columns)) if columns else columns, **kwargs)


def cut() -> None:
    """Write the children of mothers families() can keep, their crosswalk rows and the linked 1910 sexes to work/."""
    if not CHILDREN.exists():
        pl.scan_csv(linked_sex.X1900, schema_overrides={"HISTID": pl.String}).select(COLS_1900).filter(
            pl.col("MOMLOC") > 0
        ).sink_csv(CHILDREN)
    rows = pl.scan_csv(CHILDREN, schema_overrides={"HISTID": pl.String}).with_columns(
        mom=pl.col("SERIAL") * 1000 + pl.col("MOMLOC")
    )
    qualifying = (pl.col("STEPMOM") == 0) & (pl.col("AGE") <= 12) & pl.col("SEX").is_in([1, 2])
    moms = rows.filter(qualifying).group_by("mom").len().filter(pl.col("len") >= sc.MIN_SIBSHIP).select("mom")
    rows.join(moms, on="mom", how="semi").drop("mom").sink_csv(CUT_1900)
    kids = pl.scan_csv(CUT_1900, schema_overrides={"HISTID": pl.String}).select("HISTID")
    pl.scan_parquet(linked_sex.LINKS).join(kids, left_on="histid1900", right_on="HISTID", how="semi").sink_parquet(
        CUT_LINKS
    )
    later = pl.scan_parquet(CUT_LINKS).select("histid1910")
    pl.scan_csv(linked_sex.X1910, schema_overrides={"HISTID": pl.String}).select("HISTID", "SEX").join(
        later, left_on="HISTID", right_on="histid1910", how="semi"
    ).sink_csv(CUT_1910)
    for f in (CUT_1900, CUT_LINKS, CUT_1910):
        print(f"{f}: {f.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    cut()
    linked_sex.X1900, linked_sex.LINKS, linked_sex.X1910 = CUT_1900, CUT_LINKS, CUT_1910
    sc.pl = _Polars()  # ty: ignore[invalid-assignment]  # swaps only families()' polars handle
    linked_sex.build()
