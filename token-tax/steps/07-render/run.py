"""Render the result tables as one static HTML page with click-to-sort columns, no CDN and no external files."""

import html

import polars as pl

from token_tax.store import WORK, step_dir, write_atomic

SORT = """<script>
document.querySelectorAll("th").forEach((th, col) => th.addEventListener("click", () => {
  const body = th.closest("table").tBodies[0];
  const asc = th.dataset.asc !== "1";
  th.dataset.asc = asc ? "1" : "0";
  const key = r => { const t = r.cells[col].textContent; const n = parseFloat(t); return isNaN(n) ? t : n; };
  [...body.rows].sort((a, b) => (key(a) > key(b) ? 1 : -1) * (asc ? 1 : -1)).forEach(r => body.append(r));
}));
</script>"""
STYLE = """<style>
:root { color-scheme: light dark; --bg: #fff; --fg: #111; --rule: #ccc; }
@media (prefers-color-scheme: dark) { :root { --bg: #111; --fg: #eee; --rule: #444; } }
body { background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, sans-serif; margin: 0 auto;
       max-width: 72rem; padding: 1rem; }
table { border-collapse: collapse; margin: 1rem 0 2rem; display: block; overflow-x: auto; }
th, td { border-bottom: 1px solid var(--rule); padding: .25rem .6rem; text-align: right; white-space: nowrap; }
th { cursor: pointer; } td:first-child, th:first-child { text-align: left; }
</style>"""


def table(frame: pl.DataFrame) -> str:
    """Return one escaped HTML table."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in frame.columns)
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(f'{v:.3f}' if isinstance(v, float) else str(v))}</td>" for v in row)
        + "</tr>"
        for row in frame.iter_rows()
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def main() -> None:
    """Write `site/index.html` from the derived tables and the output-side answers."""
    ratios = pl.read_parquet(WORK / "05-derive" / "ratios.parquet")
    documents = pl.read_parquet(WORK / "05-derive" / "result.parquet")
    everything = pl.read_parquet(WORK / "06-output-side" / "result.parquet")
    answers = everything.filter(pl.col("run") == "main")
    side_tests = (
        everything.filter(pl.col("counts"), pl.col("run") != "main")
        .group_by("run", "model", "lang")
        .agg(
            answers=pl.len(),
            output_tokens=pl.col("output_tokens").mean(),
            reasoning_tokens=pl.col("reasoning_tokens").mean(),
        )
        .sort("run", "model", "lang")
    )
    output = (
        answers.filter(pl.col("counts"))
        .group_by("model", "lang")
        .agg(output_tokens=pl.col("output_tokens").mean(), reasoning_tokens=pl.col("reasoning_tokens").mean())
        .join(
            answers.filter(pl.col("counts"), pl.col("lang") == "en")
            .group_by("model")
            .agg(en=pl.col("output_tokens").mean()),
            on="model",
        )
        .with_columns(ratio=pl.col("output_tokens") / pl.col("en"))
        .drop("en")
        .sort("model", "ratio")
    )
    sections = [
        ("Input tokens relative to English", ratios),
        ("Tokens and input cost per document", documents),
        ("Output tokens relative to English, answers that pass the completion check", output),
        ("Mean output tokens under the English-instruction and effort tests, answers that pass the check", side_tests),
    ]
    body = "".join(f"<h2>{html.escape(title)}</h2>{table(frame=frame)}" for title, frame in sections)
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>EU language token tax</title>{STYLE}</head><body><h1>EU language token tax</h1>{body}{SORT}"
        "</body></html>"
    )
    write_atomic(path=step_dir(step="07-render") / "site" / "index.html", data=page.encode("utf-8"))


if __name__ == "__main__":
    main()
