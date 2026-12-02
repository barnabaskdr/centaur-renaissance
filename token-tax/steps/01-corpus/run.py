"""Fix the sample of NTREX-128 news, DGT-TM legal segments, whole EUR-Lex acts, ParlaMint-HU speeches and HU Wikipedia.

Units are ranked by sha256(seed|source|unit_id), so the language never enters selection. Parallel sources choose on
the English side and every other language takes the same IDs, with gaps written to `missing.jsonl`, not intersected
away. Output is canonical JSONL per (source, language) plus `manifest.sha256`, which also hashes each source file.
"""

import hashlib
import heapq
import io
import re
import tarfile
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import polars as pl
from lxml import etree

from token_tax.config import ROOT, Language, languages, params
from token_tax.store import canonical_jsonl, sha256_file, step_dir, write_atomic, write_json, write_manifest

SOURCES = ROOT / "refdata" / "sources"
WIKIPEDIA = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{revision}/{shard}"
NTREX_RAW = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/{commit}/{path}"
DGT_BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DGT-TM/Resources/"
CELLAR = "http://publications.europa.eu/resource/celex/{celex}"
# Secondary legislation (sector 3): regulations, directives and decisions, e.g. 32024R1689.
CELEX_ACT = re.compile(r"^3(\d{4})([RLD])\d{4}$")
XHTML_P = "{http://www.w3.org/1999/xhtml}p"


def _key(seed: int, source: str, unit_id: str) -> str:
    return hashlib.sha256(f"{seed}|{source}|{unit_id}".encode()).hexdigest()


def _fetch(client: httpx.Client, url: str, path: Path, headers: dict[str, str] | None = None) -> int:
    """Download once to `path` and return the HTTP status, 200 for a file already on disk."""
    if path.exists():
        return 200
    for attempt in range(4):
        try:
            response = client.get(url, headers=headers or {}, follow_redirects=True)
        except httpx.TransportError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
            continue
        if response.status_code in (404, 406):
            return response.status_code
        if response.status_code >= 500 and attempt < 3:
            time.sleep(2**attempt)
            continue
        response.raise_for_status()
        write_atomic(path=path, data=response.content)
        return 200
    raise RuntimeError(f"unreachable: {url}")


def _write_cells(out: Path, source: str, rows: dict[str, list[dict]], missing: list[dict]) -> None:
    for iso, cell in rows.items():
        write_atomic(path=out / source / f"{iso}.jsonl", data=canonical_jsonl(rows=cell, key=("unit_id",)))
    write_atomic(path=out / source / "missing.jsonl", data=canonical_jsonl(rows=missing, key=("lang", "unit_id")))


def ntrex(client: httpx.Client, langs: list[Language], seed: int, out: Path) -> dict[str, str]:
    """Write every NTREX-128 sentence, keyed `doc_id:line`, so whole-article cost is a group-by."""
    commit = params()["corpus"]["ntrex_commit"]
    base = SOURCES / "ntrex" / commit
    hashes: dict[str, str] = {}
    paths = {"DOCUMENT_IDS.tsv": base / "DOCUMENT_IDS.tsv"}
    for lang in langs:
        kind = "src" if lang.ntrex_code == "eng" else "ref"
        paths[lang.iso] = base / f"newstest2019-{kind}.{lang.ntrex_code}.txt"
    for name, path in paths.items():
        remote = name if name == "DOCUMENT_IDS.tsv" else f"NTREX-128/{path.name}"
        status = _fetch(client=client, url=NTREX_RAW.format(commit=commit, path=remote), path=path)
        if status != 200:
            raise RuntimeError(f"NTREX file {remote} returned {status}")
        hashes[f"source/ntrex/{path.name}"] = sha256_file(path=path)
    doc_ids = paths["DOCUMENT_IDS.tsv"].read_text(encoding="utf-8").splitlines()
    rows: dict[str, list[dict]] = {}
    for lang in langs:
        lines = paths[lang.iso].read_text(encoding="utf-8").splitlines()
        if len(lines) != len(doc_ids):
            raise ValueError(f"NTREX {lang.iso}: {len(lines)} lines against {len(doc_ids)} document IDs")
        rows[lang.iso] = [
            {
                "unit_id": f"{doc}:{n:04d}",
                "doc_id": doc,
                "key": _key(seed=seed, source="ntrex", unit_id=f"{doc}:{n:04d}"),
                "text": text.strip(),
            }
            for n, (doc, text) in enumerate(zip(doc_ids, lines, strict=True), start=1)
        ]
    _write_cells(out=out, source="ntrex", rows=rows, missing=[])
    return hashes


def _dgt_lang(code: str) -> str:
    return code.split("-")[0].upper()


def _tmx_units(data: bytes, celex: str) -> Iterator[tuple[str, dict[str, str]]]:
    """Yield (`celex:position`, {DGT code: segment}) per translation unit of one TMX file."""
    for position, (_, tu) in enumerate(etree.iterparse(io.BytesIO(data), tag="tu"), start=1):
        segs: dict[str, str] = {}
        for tuv in tu.iterfind("tuv"):
            lang = tuv.get("{http://www.w3.org/XML/1998/namespace}lang") or tuv.get("lang") or ""
            seg = tuv.find("seg")
            if seg is not None:
                text = "".join(seg.itertext()).strip()
                if text:
                    segs[_dgt_lang(code=lang)] = text
        tu.clear()
        yield f"{celex}:{position:05d}", segs


def dgt(langs: list[Language], seed: int, out: Path) -> tuple[dict[str, str], list[str]]:
    """Choose `dgt_units` units on the English side and return source hashes and the CELEX acts complete in every language."""
    corpus = params()["corpus"]
    min_year = corpus["dgt_min_celex_year"]
    want = {lang.dgt_code for lang in langs if lang.dgt_code}
    hashes: dict[str, str] = {}
    heap: list[tuple[str, str, dict[str, str]]] = []  # max-heap on key via negated ordering below
    complete: list[str] = []
    for volume in corpus["dgt_volumes"]:
        path = SOURCES / Path(volume).name
        if not path.exists():
            with httpx.Client(timeout=600) as client:
                _fetch(client=client, url=DGT_BASE + volume, path=path)
        hashes[f"source/dgt/{path.name}"] = sha256_file(path=path)
        with zipfile.ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                celex = Path(member).stem
                match = CELEX_ACT.match(celex)
                if not match or int(match.group(1)) < min_year:
                    continue
                seen: set[str] = set()
                for unit_id, segs in _tmx_units(data=archive.read(member), celex=celex):
                    seen |= segs.keys()
                    if "EN" not in segs:
                        continue
                    key = _key(seed=seed, source="dgt", unit_id=unit_id)
                    entry = (_invert(key=key), unit_id, segs)
                    if len(heap) < corpus["dgt_units"]:
                        heapq.heappush(heap, entry)
                    elif entry[0] > heap[0][0]:
                        heapq.heapreplace(heap, entry)
                if want <= seen:
                    complete.append(celex)
    rows: dict[str, list[dict]] = {lang.iso: [] for lang in langs if lang.dgt_code}
    missing: list[dict] = []
    for inverted, unit_id, segs in heap:
        key = _invert(key=inverted)
        for lang in langs:
            if not lang.dgt_code:
                continue
            if lang.dgt_code in segs:
                rows[lang.iso].append({"unit_id": unit_id, "key": key, "text": segs[lang.dgt_code]})
            else:
                missing.append({"lang": lang.iso, "unit_id": unit_id})
    _write_cells(out=out, source="dgt", rows=rows, missing=missing)
    return hashes, complete


def _invert(key: str) -> str:
    # heapq is a min-heap. Inverting each hex digit keeps the smallest keys and is its own inverse.
    return key.translate(str.maketrans("0123456789abcdef", "fedcba9876543210"))


def _xhtml_text(path: Path) -> str:
    """Return an act's paragraphs, one per line, from the `p` elements that hold all body text in the Publications Office XHTML."""
    tree = etree.parse(str(path), parser=etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False))
    paragraphs = (" ".join("".join(str(t) for t in p.itertext()).split()) for p in tree.iter(XHTML_P))
    return "\n".join(text for text in paragraphs if text)


def eurlex(client: httpx.Client, langs: list[Language], seed: int, out: Path, celexes: list[str]) -> dict[str, str]:
    """Fetch the `eurlex_acts` lowest-keyed complete acts in every EU language as whole documents."""
    chosen = sorted(celexes, key=lambda c: _key(seed=seed, source="eurlex", unit_id=c))[
        : params()["corpus"]["eurlex_acts"]
    ]
    hashes: dict[str, str] = {}
    rows: dict[str, list[dict]] = {lang.iso: [] for lang in langs if "eurlex" in lang.sources}
    missing: list[dict] = []
    for celex in chosen:
        for lang in langs:
            if "eurlex" not in lang.sources:
                continue
            path = SOURCES / "eurlex" / celex / f"{lang.iso3}.xhtml"
            headers = {"Accept": "application/xhtml+xml", "Accept-Language": lang.iso3}
            status = _fetch(client=client, url=CELLAR.format(celex=celex), path=path, headers=headers)
            if status != 200:
                missing.append({"lang": lang.iso, "unit_id": celex})
                continue
            hashes[f"source/eurlex/{celex}/{path.name}"] = sha256_file(path=path)
            key = _key(seed=seed, source="eurlex", unit_id=celex)
            rows[lang.iso].append({"unit_id": celex, "key": key, "text": _xhtml_text(path=path)})
    _write_cells(out=out, source="eurlex", rows=rows, missing=missing)
    return hashes


def _speeches(path: Path) -> Iterator[tuple[str, str]]:
    """Yield (utterance ID, text) from the plain-text layer, whose lines are `u-id<TAB>text`."""
    with tarfile.open(path, mode="r:gz") as archive:
        for member in archive:
            name = member.name
            if not (member.isfile() and "/ParlaMint-HU.txt/" in f"/{name}" and name.endswith(".txt")):
                continue
            if name.endswith("00README.txt"):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            for line in io.TextIOWrapper(handle, encoding="utf-8"):
                unit_id, _, text = line.rstrip("\n").partition("\t")
                if text.strip():
                    yield unit_id, text.strip()


def parlamint(client: httpx.Client, seed: int, out: Path) -> dict[str, str]:
    """Take the lowest-keyed whole Hungarian speeches up to `parlamint_bytes` of UTF-8."""
    corpus = params()["corpus"]
    path = SOURCES / "ParlaMint-HU.tgz"
    _fetch(client=client, url=corpus["parlamint_url"], path=path)
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != corpus["parlamint_md5"]:
        raise ValueError(f"ParlaMint-HU.tgz MD5 {md5} differs from the published {corpus['parlamint_md5']}")
    ranked = sorted(
        (_key(seed=seed, source="parlamint", unit_id=uid), uid, len(text.encode("utf-8")))
        for uid, text in _speeches(path=path)
    )
    chosen: set[str] = set()
    total = 0
    for _, uid, size in ranked:
        if total + size > corpus["parlamint_bytes"]:
            break
        chosen.add(uid)
        total += size
    rows = [
        {"unit_id": uid, "key": _key(seed=seed, source="parlamint", unit_id=uid), "text": text}
        for uid, text in _speeches(path=path)
        if uid in chosen
    ]
    _write_cells(out=out, source="parlamint", rows={"hu": rows}, missing=[])
    return {f"source/parlamint/{path.name}": sha256_file(path=path)}


def wikipedia(client: httpx.Client, seed: int, out: Path) -> dict[str, str]:
    """Take the lowest-keyed whole Hungarian Wikipedia articles up to `wikipedia_bytes`, ranked over every shard."""
    corpus = params()["corpus"]
    revision = corpus["wikipedia_revision"]
    paths = []
    for shard in corpus["wikipedia_shards"]:
        path = SOURCES / "wikipedia" / revision / Path(shard).name
        _fetch(client=client, url=WIKIPEDIA.format(revision=revision, shard=shard), path=path)
        paths.append(path)
    sizes = pl.concat(
        [pl.read_parquet(p, columns=["id", "text"]).select("id", size=pl.col("text").str.len_bytes()) for p in paths]
    )
    ranked = sorted((_key(seed=seed, source="wikipedia", unit_id=uid), uid, size) for uid, size in sizes.iter_rows())
    chosen: set[str] = set()
    total = 0
    for _, uid, size in ranked:
        if total + size > corpus["wikipedia_bytes"]:
            break
        chosen.add(uid)
        total += size
    rows = [
        {"unit_id": uid, "key": _key(seed=seed, source="wikipedia", unit_id=uid), "text": text}
        for p in paths
        for uid, text in pl.read_parquet(p, columns=["id", "text"]).filter(pl.col("id").is_in(list(chosen))).iter_rows()
    ]
    _write_cells(out=out, source="wikipedia", rows={"hu": rows}, missing=[])
    return {f"source/wikipedia/{p.name}": sha256_file(path=p) for p in paths}


def main() -> None:
    """Build every corpus cell from scratch and write the manifest last."""
    started = time.time()
    out = step_dir(step="01-corpus")
    (out / "manifest.sha256").unlink(missing_ok=True)
    seed = params()["corpus"]["seed"]
    langs = languages()
    hashes: dict[str, str] = {}
    with httpx.Client(timeout=120) as client:
        hashes |= ntrex(client=client, langs=[lang for lang in langs if "ntrex" in lang.sources], seed=seed, out=out)
        dgt_hashes, complete = dgt(langs=[lang for lang in langs if "dgt" in lang.sources], seed=seed, out=out)
        hashes |= dgt_hashes
        eu = [lang for lang in langs if "eurlex" in lang.sources]
        hashes |= eurlex(client=client, langs=eu, seed=seed, out=out, celexes=complete)
        hashes |= parlamint(client=client, seed=seed, out=out)
        hashes |= wikipedia(client=client, seed=seed, out=out)
    counts = {
        p.relative_to(out).as_posix(): sum(1 for _ in p.open(encoding="utf-8")) for p in sorted(out.rglob("*.jsonl"))
    }
    write_json(
        path=out / "meta.json",
        payload={
            "built_on": time.strftime("%Y-%m-%d"),
            "seed": seed,
            "runtime_s": round(time.time() - started),
            "rows": counts,
        },
    )
    overall = write_manifest(directory=out, extra=hashes)
    print(f"✅ manifest {overall}")


if __name__ == "__main__":
    main()
