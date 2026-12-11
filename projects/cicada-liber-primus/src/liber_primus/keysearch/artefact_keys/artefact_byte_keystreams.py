"""Roadmap #006.4: 3301's artefacts as keystreams, after the 2013 tweets ⊕ 761.MP3 precedent. Each byte file (mod 29 or
bytes under 232) and number list is tried at every offset in its first 64 KiB on each unsolved head, both signs, by
a 30-rune prefilter and b_skipdec's skip beam. Also tests whether the 2013 cookies hash in-book phrases.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.artefact_byte_keystreams
"""

import gzip
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.book_number_keys import hex2014
from liber_primus.keysearch.shared_engines.hash_derived_keys import seeds
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

RAW = lp.RAW
A13 = RAW / "cicada3301" / "assets" / "2013"
A14 = RAW / "cicada3301" / "assets" / "2014"
HEAD = 200
PRE = 30
TOP = 8
SPAN: int = 65_536
HIT = -4.50
COOKIES = {
    "167": "6941f707ff39d259ff71657a79cb6b54c184d2f0455810109c1a960860bde0e6",
    "761": "7bc1e7805ccfa518920f0d94fc4e8f7dbd83287a03b337b89109cd2287befae5",
}


def hexdump_bytes(path: Path) -> bytes:
    """xxd lines 'offset: hex'; the 2013 tweets were posted as such a dump."""
    return bytes.fromhex("".join(m for m in re.findall(r"^[0-9a-f]+: ([0-9a-f]+)", path.read_text(), re.M)))


def hint_numbers() -> dict[str, list[int]]:
    """Return the number lists read from the never-used hints file."""
    text = (RAW / "cicada3301" / "hints_never_used.md").read_text(encoding="utf-8")
    ps = "".join(re.findall(r"\d+", text[text.index("    P.S. ") : text.index("The P.S. string")]))
    telnet = text[text.index("\tprimes\n") : text.index("Missing primes")]
    missing = text[text.index("Missing primes") : text.index("## trailing spaces")]
    tl = [int(x) for x in re.findall(r"\d+", telnet)]
    ms = [int(x) for x in re.findall(r"\d+", missing)]
    squares = [int(x) for x in re.findall(r"\d+", (A14 / "stage07" / "magicsquares.txt").read_text())]
    return {
        "P.S. digits": [int(d) for d in ps],
        "P.S. digit pairs": [int(ps[i : i + 2]) for i in range(0, len(ps) - 1, 2)],
        "telnet primes": tl,
        "telnet primes, phi": [p - 1 for p in tl],
        "telnet missing primes": ms,
        "telnet missing primes, phi": [p - 1 for p in ms],
        "magic squares": squares,
        "cookie bytes 167 then 761": list(bytes.fromhex(COOKIES["167"] + COOKIES["761"])),
    }


def byte_files() -> dict[str, bytes]:
    """Return the byte files of 3301 artefacts, keyed by name."""
    blobs = {}
    for n in ("00", "01", "02"):
        t = (RAW / "iddqd" / "lp_outguessed" / f"{n}.txt").read_text()
        blobs[f"LP OutGuess blob {n}"] = bytes.fromhex("".join(re.findall(r"^[0-9a-f]{20,}$", t, re.M)))
    strings = (RAW / "iddqd" / "byte-strings" / "byte-strings").read_text()
    return {
        "_560.00": (A13 / "cicados" / "DATA" / "_560.00").read_bytes(),
        "560.13": (A13 / "cicados" / "DATA" / "560.13").read_bytes(),
        "560.17": (A13 / "cicados" / "DATA" / "560.17").read_bytes(),
        "wisdom": (A13 / "cicados" / "tmp" / "wisdom").read_bytes(),
        "761.MP3": (A13 / "cicados" / "AUDIO" / "761.MP3").read_bytes(),
        "twitter.txt bytes": hexdump_bytes(path=A13 / "twitter.txt"),
        "2014 index.mp3": (A14 / "stage07" / "index.mp3").read_bytes(),
        "2014 index.3.mp3": (A14 / "stage08" / "index.3.mp3").read_bytes(),
        "2014 index.gz": (A14 / "stage06" / "index.gz").read_bytes(),
        "2014 index.gz unpacked": gzip.decompress((A14 / "stage06" / "index.gz").read_bytes()),
        **{f"2014 hex string {i + 1}": h for i, h in enumerate(hex2014())},
        **{
            f"onion byte string {i + 1}": bytes.fromhex(h) for i, h in enumerate(re.findall(r"[0-9a-f]{200,}", strings))
        },
        **blobs,
    }


def streams() -> dict[str, np.ndarray]:
    """Return the key streams of every byte file, taken mod 29 and with bytes rejected."""
    out = {}
    for name, b in byte_files().items():
        a = np.frombuffer(b[: SPAN + 3 * HEAD], dtype=np.uint8).astype(np.int64)
        out[f"{name} mod"] = a % lp.N
        out[f"{name} reject"] = a[a < 232] % lp.N
    for name, xs in hint_numbers().items():
        out[name] = np.array(xs) % lp.N
    seen, uniq = set(), {}
    for name, k in out.items():  # the onion byte strings are the 2014 hex strings again
        if (key := k.tobytes()) not in seen:
            seen.add(key)
            uniq[name] = k
    return uniq


def search(c: list[int], k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Return the best skip-aware beam score over the prefilter's top offsets and both signs."""
    n = min(SPAN, len(k) - PRE)
    if n <= 0:
        return -99.0, ""
    win = np.lib.stride_tricks.sliding_window_view(k, PRE)[:n]
    best = (-99.0, "")
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * win) % lp.N)
        for off in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c, k=list(k), off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def cookie_preimages() -> None:
    """Test whether the 2013 cookies are SHA-256-family hashes of in-book candidate strings."""
    cands = set(seeds()) | {s.encode() for s in ("167", "761", "3301", "1033", "p7amjopgric7dfdi", "cicada")}
    cands |= {c + b"\n" for c in list(cands)}
    targets = set(COOKIES.values())
    tried, found = 0, []
    for s in cands:
        for name in ("sha256", "sha3_256", "blake2s"):
            tried += 1
            h = hashlib.new(name, s).hexdigest()
            if h in targets:
                found.append((name, s))
        tried += 1
        if hashlib.sha256(hashlib.sha256(s).digest()).hexdigest() in targets:
            found.append(("double sha256", s))
    print(f"cookie preimage test: {tried} hash evaluations over {len(cands)} in-book candidates; matches {found}")


def main() -> None:
    """Run the plants, the byte-stream and number-list searches and the cookie preimage test."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram(plain)
    ks = streams()
    print(f"python {sys.version.split()[0]}; key streams {len(ks)}; offsets ≤ {SPAN}; prefilter {PRE} runes, top {TOP}")
    for name, k in ks.items():
        print(f"   {name}: {len(k)} key runes")

    ctrl_model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = ks["wisdom mod"]
    out, j = [], 1234
    for pr in plain[3][:HEAD]:
        c = (pr + k[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + k[j]) % lp.N
            j += 1
        out.append(int(c))
    sc, desc = search(c=out, k=k, model=ctrl_model)
    print(f"control: segment 4 under wisdom mod at offset 1234 with skips → {sc:.3f} ({desc[:22]}); hit: {sc >= HIT}")

    rows = []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w][:HEAD]
        if len(c) < HEAD:  # as in #004.2, only segments with a full 200-rune head
            continue
        cn = dshuffle(c=np.array(c), rng=rng)
        for name, k in ks.items():
            real, desc = search(c=c, k=k, model=model)
            null, _ = search(c=cn, k=k, model=model)
            rows.append((real, null, name, i, desc))
        print(f"   segment {i} done", flush=True)
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(
        f"searches {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; real hits {int((real >= HIT).sum())}"
        f", null hits {int((null >= HIT).sum())}; trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} segment {r[3]} {r[4]}")
    cookie_preimages()


if __name__ == "__main__":
    main()
