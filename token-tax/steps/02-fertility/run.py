"""Count tokens per corpus unit with every open tokeniser, locally, at a recorded Hugging Face revision.

Every tokeniser is downloaded and checked before any corpus text is read, so a gated or broken one stops the run
instead of leaving a gap. Counts exclude special tokens. Each (tokeniser, cell) lands in its own parquet file.
"""

import argparse
import io
import sys
import time

import polars as pl

from token_tax.config import models
from token_tax.corpus import cells, read_cell, word_count
from token_tax.store import step_dir, write_atomic, write_json
from token_tax.tokenisers import counts, harness, load


def preflight() -> None:
    """Load and harness-check every open tokeniser without reading corpus text or writing anything, and exit 1 on any failure."""
    failed = False
    for model in (m for m in models() if m.access == "open"):
        try:
            revision, tokeniser = load(model=model)
            print(
                f"✅ {model.key} @ {revision[:12]} round-trip failures: {harness(key=model.key, tokeniser=tokeniser)}"
            )
        except Exception as err:  # noqa: BLE001 - preflight reports every tokeniser, so any load error is printed
            failed = True
            print(f"❌ {model.key}: {type(err).__name__}: {str(err).splitlines()[0][:200]}")
    sys.exit(1 if failed else 0)


def main() -> None:
    """Load and check every open tokeniser, then fill each missing (tokeniser, cell) file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true", help="check the tokenisers load, reading no corpus text")
    if parser.parse_args().preflight:
        preflight()
    started = time.time()
    out = step_dir(step="02-fertility")
    (out / "result.parquet").unlink(missing_ok=True)
    loaded = {m.key: load(model=m) for m in models() if m.access == "open"}
    meta = {
        key: {"revision": rev, "round_trip_failures": harness(key=key, tokeniser=tok)}
        for key, (rev, tok) in loaded.items()
    }
    frames: list[pl.DataFrame] = []
    for key, (revision, tokeniser) in loaded.items():
        for cell in cells():
            path = out / f"{key}@{revision}" / cell.source / f"{cell.lang}.parquet"
            if not path.exists():
                rows = read_cell(cell=cell)
                texts = [row["text"] for row in rows]
                frame = pl.DataFrame(
                    {
                        "unit_id": [row["unit_id"] for row in rows],
                        "doc_id": [row.get("doc_id", row["unit_id"]) for row in rows],
                        "tokens": counts(tokeniser=tokeniser, texts=texts),
                        "words": [word_count(text=t) for t in texts],
                        "chars": [len(t) for t in texts],
                        "bytes": [len(t.encode("utf-8")) for t in texts],
                    }
                )
                buffer = io.BytesIO()
                frame.write_parquet(buffer)
                write_atomic(path=path, data=buffer.getvalue())
            frames.append(
                pl.read_parquet(path).with_columns(
                    model=pl.lit(key), revision=pl.lit(revision), source=pl.lit(cell.source), lang=pl.lit(cell.lang)
                )
            )
    write_json(
        path=out / "meta.json",
        payload={
            "measured_on": time.strftime("%Y-%m-%d"),
            "runtime_s": round(time.time() - started),
            "tokenisers": meta,
        },
    )
    buffer = io.BytesIO()
    pl.concat(frames).write_parquet(buffer)
    write_atomic(path=out / "result.parquet", data=buffer.getvalue())
    print(f"✅ {len(loaded)} tokenisers over {len(cells())} cells")


if __name__ == "__main__":
    main()
