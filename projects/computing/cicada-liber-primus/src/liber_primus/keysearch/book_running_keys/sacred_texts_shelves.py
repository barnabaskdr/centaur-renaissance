"""Roadmap #076.1: every page on the 2014 sacred-texts.com /oto/ and /bud/zen/ shelves as #008.2 keystreams (heads and
#072.1's windows) and #074.2 book codes, pooled per family under #075.1's rules; pages cache in raw/keytexts/sacred.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.sacred_texts_shelves
"""

import hashlib
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_codes_and_word_keys import word_sum_book_codes as r74
from liber_primus.keysearch.book_running_keys import mid_window_streams as r72
from liber_primus.keysearch.book_running_keys import zen_buddhism_text as r75
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

WB = "https://web.archive.org/web/2014id_/https://www.sacred-texts.com/"
SHELVES = ("oto", "bud/zen")
TESTED = {"oto/engccxx.htm", "bud/zen/mumonkan.htm"}
DIR = k1.KT / "sacred"
MIN_RUNES = 500


def _get(path: str) -> bytes | None:
    f = DIR / path.replace("/", "_")
    gone = f.with_name(f.name + ".gone")
    if f.exists():
        return f.read_bytes()
    if gone.exists():
        print(f"   fetch failed {path}: {gone.read_text()}")
        return None
    for wait in (4, 30, 120):
        time.sleep(wait)
        r = subprocess.run(["curl", "-sSLf", "-m", "60", WB + path], capture_output=True, check=False)
        if r.returncode == 0:
            data = r.stdout
            break
    else:
        print(f"   fetch failed {path}: {r.stderr.decode().strip()}")
        if "returned error: 4" in r.stderr.decode():
            # a 4xx from the archive is permanent, unlike a timeout; later loads skip the three retries' 154 s of waits
            gone.write_text(r.stderr.decode().strip())
        return None
    f.write_bytes(data)
    return data


def pages() -> list[str]:
    """Return the shelf pages linked from each 2014 shelf index, minus those already tested."""
    DIR.mkdir(exist_ok=True)
    out = []
    for shelf in SHELVES:
        raw = _get(f"{shelf}/index.htm")
        if raw is None:
            raise SystemExit(f"shelf index {shelf} not fetched")
        index = raw.decode("latin-1")
        for href in re.findall(r'(?i)<a href="([^"#:]+)', index):
            path = f"{shelf}/{href}"
            if href.startswith("..") or href.endswith("index.htm") or path in TESTED or path in out:
                continue
            out.append(path)
    return out


def texts() -> dict[str, list[list[int]]]:
    """Return each fetched page with at least MIN_RUNES runes as rune words."""
    out, short, failed = {}, [], []
    for path in pages():
        data = _get(path)
        if data is None:
            failed.append(path)
            continue
        t = data.decode("latin-1")
        ws = [w for w in words(text=k1._strip_html(t) if path.endswith("htm") else t) if w]
        if sum(map(len, ws)) < MIN_RUNES:
            short.append(path)
            continue
        out[path] = ws
    files = sorted(f for f in DIR.iterdir() if f.suffix != ".gone")
    digest = hashlib.sha256("".join(hashlib.sha256(f.read_bytes()).hexdigest() for f in files).encode()).hexdigest()
    print(f"#076.1 pages {len(out)} kept; under {MIN_RUNES} runes {len(short)}; failed {len(failed)} {failed}")
    print(f"   cache files {len(files)}, {sum(f.stat().st_size for f in files) // 1024} KB, sha256 of hashes {digest}")
    return out


def streams(ts: dict[str, list[list[int]]], ctrl: float) -> None:
    """Search every shelf text forwards and reversed as keystreams on the heads and windows."""
    items = {}
    for name, ws in ts.items():
        for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
            for t, k in k1.transforms(ws=w).items():
                items[f"{name}{direction} :: {t}"] = k.astype(np.int64)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(r75._work, items.items(), chunksize=4) for r in rs]
    k1.report(label=f"#076.1 streams over {len(ts)} pages", rows=rows, ctrl=ctrl)


def book_codes(ts: dict[str, list[list[int]]], *, rng) -> None:
    """Test every shelf text as a word-level and letter-level book code against shuffles."""
    segs = lp.segments()
    sums = {i: np.array([t3.gsum(w) for w in segs[i][0]]) for i in lp.UNSOLVED if sum(map(len, segs[i][0])) >= 200}
    for level in ("word", "letter"):
        rows = []
        for name, ws in ts.items():
            flat = np.array([r for w in ws for r in w])
            for i, s in sums.items():
                for way, v in r74.ways(s=s, n=len(ws) if level == "word" else len(flat)).items():
                    if len(v) < 3:
                        continue
                    if level == "word":
                        real, null = r72.cell(idx=v, words=ws, rng=rng)
                    else:
                        real, null = r74.letter_cell(idx=v, flat=flat, rng=rng)
                    rows.append((real, null, name, i, way, len(v)))
        hits = [r for r in rows if r[0] >= k1.HIT and r[0] > r[1]]
        beat = sum(r[0] > r[1] for r in rows)
        print(
            f"#076.1 {level} book codes: cells {len(rows)}; real max {max(rows)[0]:.3f}; beat every shuffle {beat} "
            f"(chance about {len(rows) / (r72.SHUFFLES + 1):.1f}); hits {len(hits)}"
        )
        for r in sorted(rows, reverse=True)[:5]:
            print(f"   {r[0]:.3f} (shuffle max {r[1]:.3f}) {r[2]} | segment {r[3]}, {r[4]}, items {r[5]}")
        sys.stdout.flush()


def main() -> None:
    """Fetch the shelf pages, then run the keystream and book-code searches with their controls."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; shelves {SHELVES}; shuffles {r72.SHUFFLES}")
    ts = texts()
    print(f"   runes {sum(sum(map(len, ws)) for ws in ts.values())}")
    sys.stdout.flush()
    r74.controls(ts={r74.CONTROL: r74.texts()[r74.CONTROL]}, rng=rng)
    streams(ts=ts, ctrl=k1.controls()["K2"])
    book_codes(ts=ts, rng=rng)


if __name__ == "__main__":
    main()
