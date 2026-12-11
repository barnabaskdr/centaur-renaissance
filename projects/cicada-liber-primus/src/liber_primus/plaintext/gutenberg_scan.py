"""Roadmap #016.4: #015.1's word-length scan over up to 10,000 English Gutenberg texts, subject-matched ones first,
then a seeded random fill. Each text is fetched from the pglaf mirror, reduced to its rune word lengths and dropped;
only the best window per text is logged. Rerunning resumes.
Usage: lab.py run cicada-liber-primus liber_primus.plaintext.gutenberg_scan
"""

import csv
import gzip
import io
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.plaintext import word_length_scan as t1

CATALOG = lp.RAW / "gutenberg_catalog" / "pg_catalog.csv.gz"
LOG = lp.RESULTS / "u4_gutenberg_log.jsonl"
MIRROR = "https://aleph.pglaf.org/cache/epub/{n}/pg{n}.txt"
TOTAL = 10_000
THREADS = 8
SUBJECTS = re.compile(
    r"philosoph|religio|occult|mystic|magic|esoteric|spiritual|buddhis|tao|hermetic|mytholog|poetry", re.IGNORECASE
)


def selection() -> list[int]:
    """Return text numbers in the committed order: subject matches by number, then a seed-3301 shuffle of the rest."""
    with gzip.open(CATALOG, "rt", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Type"] == "Text" and r["Language"] == "en"]
    first = [int(r["Text#"]) for r in rows if SUBJECTS.search(r["Subjects"] + " " + r["Bookshelves"])]
    rest = np.array(sorted(int(r["Text#"]) for r in rows if int(r["Text#"]) not in set(first)))
    rest = list(np.random.default_rng(3301).permutation(rest))
    return (sorted(first) + [int(x) for x in rest])[:TOTAL]


def body(raw: str) -> str:
    """Return the text between Gutenberg's START and END lines, or all of it when they are missing."""
    s = re.search(r"\*\*\* ?START OF.*?\*\*\*", raw)
    e = re.search(r"\*\*\* ?END OF", raw)
    return raw[s.end() if s else 0 : e.start() if e else len(raw)]


def fetch(n: int) -> np.ndarray | None:
    """Return the capped word lengths of a Gutenberg text, retrying on network errors, else None."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(MIRROR.format(n=n), timeout=60) as r:
                raw = io.TextIOWrapper(r, encoding="utf-8", errors="replace").read()
            return np.minimum([len(w) for w in e6.words(body(raw)) if w], t1.CAP)
        except OSError:
            time.sleep(5 * (attempt + 1))
    return None


def queries() -> list[tuple[str, int, np.ndarray]]:
    """Return the unsolved segments' word-length sequences and their reversed nulls."""
    segs = lp.segments()
    out = []
    for i in lp.UNSOLVED:
        seq = np.minimum([len(w) for w in segs[i][0]], t1.CAP)
        if len(seq) >= t1.WINDOW:
            out += [("unsolved", i, np.asarray(seq)), ("null", i, np.asarray(seq[::-1]))]
    return out


def query_index(qs: list[tuple[str, int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return every query seed's key, sorted, with its query number and position."""
    keys, qn, pos = [], [], []
    for n, (_, _, seq) in enumerate(qs):
        k = t1.keys(seq)
        keys.append(k)
        qn.append(np.full(len(k), n))
        pos.append(np.arange(len(k)))
    keys, qn, pos = np.concatenate(keys), np.concatenate(qn), np.concatenate(pos)
    o = np.argsort(keys, kind="stable")
    return keys[o], qn[o], pos[o]


def scan_text(a: np.ndarray, *, qs: list[tuple[str, int, np.ndarray]], index: tuple) -> dict[str, list]:
    """Score only the windows around each exact seed, which any window at the hit line must contain."""
    if len(a) < t1.WINDOW:
        return {}
    keys, qn, qpos = index
    tk = t1.keys(a)
    lo, hi = np.searchsorted(keys, tk, "left"), np.searchsorted(keys, tk, "right")
    out = {}
    seen = set()
    for tpos in np.nonzero(hi > lo)[0]:
        for x in range(lo[tpos], hi[tpos]):
            n, q = int(qn[x]), int(qpos[x])
            d = int(tpos) - q
            if (n, d, q // t1.WINDOW) in seen:
                continue
            seen.add((n, d, q // t1.WINDOW))
            kind, i, seq = qs[n]
            i0 = max(0, q - t1.WINDOW, -d)
            i1 = min(len(seq), q + t1.SEED + t1.WINDOW, len(a) - d)
            m = (seq[i0:i1] == a[i0 + d : i1 + d]).astype(int)
            if len(m) < t1.WINDOW:
                continue
            w = np.convolve(m, np.ones(t1.WINDOW, int), "valid")
            j = int(w.argmax())
            if w[j] > out.get(kind, [0])[0]:
                out[kind] = [int(w[j]), i, i0 + j, i0 + j + d]
    return out


def main() -> None:
    """Fetch every remaining text and log each one's best window, resuming from the log."""
    qs = queries()
    index = query_index(qs)
    ids = selection()
    done = {json.loads(x)["n"] for x in LOG.read_text().splitlines()} if LOG.exists() else set()
    todo = [n for n in ids if n not in done]
    ctrl = t1.lengths(t1.corpus()["LP translation"])
    solved = [np.minimum([len(w) for w in lp.segments()[i][0]], t1.CAP) for i in (0, 1, 4)]
    print(
        f"python {sys.version.split()[0]}; selected {len(ids)}; done {len(done)}; to fetch {len(todo)}; "
        f"control {[t1.scan(np.asarray(s), ctrl, t1.keys(ctrl), np.argsort(t1.keys(ctrl), kind='stable'))[0] for s in solved]}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=THREADS) as pool, LOG.open("a") as log:
        for n, a in zip(todo, pool.map(fetch, todo), strict=False):
            row: dict[str, object] = {"n": n, "words": 0 if a is None else len(a), "failed": a is None}
            if a is not None:
                row |= scan_text(a=a, qs=qs, index=index)
            log.write(json.dumps(row) + "\n")
            log.flush()
    rows = [json.loads(x) for x in LOG.read_text().splitlines()]
    ok = [r for r in rows if not r["failed"]]
    for kind in ("unsolved", "null"):
        best = max((r for r in ok if kind in r), key=lambda r: r[kind][0])
        print(f"{kind}: max {best[kind][0]}/{t1.WINDOW} in pg{best['n']} (segment {best[kind][1]})")
    hits = [r for r in ok if r.get("unsolved", [0])[0] >= t1.NEED]
    print(f"U4: {len(ok)} texts, {sum(r['words'] for r in ok)} words, {len(rows) - len(ok)} failed; hits {hits}")


if __name__ == "__main__":
    main()
