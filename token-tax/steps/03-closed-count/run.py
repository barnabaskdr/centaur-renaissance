"""Count tokens for the closed models with each vendor's own counting endpoint and no other tokeniser.

NTREX goes one article per request, DGT in size-bounded chunks and whole documents one each. Units are grouped on the
English side so every language's request holds the same units. A one-character baseline per model is subtracted to
remove the message wrapper, and answers are cached by text hash, so a re-run only sends what is missing.
"""

import io
import os
import time

import httpx
import polars as pl

from token_tax.config import Model, models, params
from token_tax.corpus import WHOLE_DOCUMENT, Cell, cells, read_cell
from token_tax.counters import BASELINE, KEYS, Counter
from token_tax.store import step_dir, write_atomic, write_json

MODEL_URL = {
    "anthropic": "https://api.anthropic.com/v1/models/{id}",
    "openai": "https://api.openai.com/v1/models/{id}",
    "google": "https://generativelanguage.googleapis.com/v1beta/models/{id}",
}


def resolve(client: httpx.Client, closed: list[Model]) -> dict[str, dict]:
    """Confirm each closed model ID exists today and record what the vendor returns for it."""
    headers = {
        "anthropic": lambda: {"x-api-key": os.environ[KEYS["anthropic"]], "anthropic-version": "2023-06-01"},
        "openai": lambda: {"authorization": f"Bearer {os.environ[KEYS['openai']]}"},
        "google": lambda: {"x-goog-api-key": os.environ[KEYS["google"]]},
    }
    resolved: dict[str, dict] = {}
    for model in closed:
        vendor = model.vendor or ""
        response = client.get(MODEL_URL[vendor].format(id=model.api_id), headers=headers[vendor]())
        resolved[model.key] = {
            "api_id": model.api_id,
            "status": response.status_code,
            "resolved_on": time.strftime("%Y-%m-%d"),
        }
        if response.status_code == 200:
            resolved[model.key]["vendor_record"] = response.json()
    return resolved


def plan(rows: list[dict], limit: int) -> list[list[str]]:
    """Group English unit IDs by article where the source has one, otherwise into size-bounded chunks."""
    if "doc_id" in rows[0]:
        articles: dict[str, list[str]] = {}
        for row in rows:
            articles.setdefault(row["doc_id"], []).append(row["unit_id"])
        return [articles[doc] for doc in sorted(articles)]
    return chunks(units=sorted(r["unit_id"] for r in rows), texts={r["unit_id"]: r["text"] for r in rows}, limit=limit)


def chunks(units: list[str], texts: dict[str, str], limit: int) -> list[list[str]]:
    """Group unit IDs in order into chunks whose joined English text stays within `limit` characters."""
    out: list[list[str]] = [[]]
    size = 0
    for unit in units:
        length = len(texts[unit]) + 1
        if out[-1] and size + length > limit:
            out.append([])
            size = 0
        out[-1].append(unit)
        size += length
    return [chunk for chunk in out if chunk]


def paired(
    counter: Counter,
    baseline: int,
    cell: Cell,
    chunk: int,
    present: list[str],
    texts: dict[str, str],
    english: dict[str, str],
) -> list[dict]:
    """Count a chunk missing units in this language, and English over the same units, under one `n|lang` chunk ID."""
    return [
        {
            "model": counter.model.key,
            "source": cell.source,
            "lang": lang,
            "chunk": f"{chunk}|{cell.lang}",
            "doc_id": present[0].split(":")[0],
            "units": len(present),
            "complete": True,
            "tokens": counter.cached(text="\n".join(source[u] for u in present)) - baseline,
        }
        for lang, source in ((cell.lang, texts), ("en", english))
    ]


def main() -> None:
    """Resolve the closed models, then count every cell with every model whose key is in the environment."""
    started = time.time()
    out = step_dir(step="03-closed-count")
    (out / "result.parquet").unlink(missing_ok=True)
    axis1 = params()["axis1"]
    closed = [m for m in models() if m.access == "closed"]
    available = [m for m in closed if KEYS[m.vendor or ""] in os.environ]
    rows: list[dict] = []
    with httpx.Client(timeout=120) as client:
        write_json(path=out / "resolved_models.json", payload=resolve(client=client, closed=available))
        plans = {
            c.source: plan(rows=read_cell(cell=c), limit=axis1["count_chunk_chars"])
            for c in cells()
            if c.lang == "en" and c.source not in WHOLE_DOCUMENT
        }
        english = {
            c.source: {r["unit_id"]: r["text"] for r in read_cell(cell=c)}
            for c in cells()
            if c.lang == "en" and c.source not in WHOLE_DOCUMENT
        }
        for model in available:
            counter = Counter(
                client=client, model=model, rpm=axis1["rate_limit_rpm"][model.vendor], cache=out / "cache" / model.key
            )
            baseline = counter.cached(text=BASELINE)
            for cell in cells():
                texts = {r["unit_id"]: r["text"] for r in read_cell(cell=cell)}
                groups = [[u] for u in sorted(texts)] if cell.source in WHOLE_DOCUMENT else plans[cell.source]
                for n, group in enumerate(groups):
                    present = [u for u in group if u in texts]
                    if not present:
                        continue
                    if len(present) < len(group) and cell.source not in WHOLE_DOCUMENT and cell.lang != "en":
                        rows.extend(
                            paired(
                                counter=counter,
                                baseline=baseline,
                                cell=cell,
                                chunk=n,
                                present=present,
                                texts=texts,
                                english=english[cell.source],
                            )
                        )
                        continue
                    rows.append(
                        {
                            "model": model.key,
                            "source": cell.source,
                            "lang": cell.lang,
                            "chunk": group[0] if cell.source in WHOLE_DOCUMENT else str(n),
                            "doc_id": group[0] if cell.source in WHOLE_DOCUMENT else group[0].split(":")[0],
                            "units": len(present),
                            "complete": len(present) == len(group),
                            "tokens": counter.cached(text="\n".join(texts[u] for u in present)) - baseline,
                        }
                    )
    absent = sorted(m.key for m in closed if m not in available)
    write_json(
        path=out / "meta.json",
        payload={
            "measured_on": time.strftime("%Y-%m-%d"),
            "runtime_s": round(time.time() - started),
            "baseline_text": BASELINE,
            "absent_no_key": absent,
        },
    )
    buffer = io.BytesIO()
    pl.DataFrame(rows).write_parquet(buffer)
    write_atomic(path=out / "result.parquet", data=buffer.getvalue())
    print(f"✅ {len(available)} closed models counted, absent: {', '.join(absent) or 'none'}")


if __name__ == "__main__":
    main()
