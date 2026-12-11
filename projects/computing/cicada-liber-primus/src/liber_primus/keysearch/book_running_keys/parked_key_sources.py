"""Round #531: parked key sources under the skip rule: Debian's wamerican as a running key (#264's search), NIST beacon
pulses and Bitcoin block hashes beside 3301's dated 2014 artefacts, SHA-512 expanded as #004.2 does, and RAND's
digits as a pad. Stages: fetch (shape-checked untrusted records), control, real, rand.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.parked_key_sources
"""

import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_running_keys import macos_word_list as r264
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

KS = lp.RAW / "keysources"
WAMERICAN, RECORDS, RAND = KS / "wamerican.txt", KS / "r531_seeds.json", KS / "rand" / "digits.txt"
# The 2014 stage-6 gzip's mtime and every 2014 signature by 3301's key (p3_times), as Unix seconds.
TIMES = (
    *(1388984366, 1388993727, 1389063631, 1389064601, 1389064604, 1389064608, 1389332574, 1390112886),
    *(1390117172, 1390117182, 1390117190, 1390117197, 1390594212, 1390638417, 1396428591),
)
BEACON, CHAIN = "https://beacon.nist.gov/rest/record/{}/{}", "https://mempool.space/api"
HEX = {"beacon": re.compile(r"[0-9A-F]{128}"), "block": re.compile(r"[0-9a-f]{64}")}


def _get(url: str) -> str:
    time.sleep(1)
    req = urllib.request.Request(url, headers={"User-Agent": "research-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(200_000).decode("utf-8", errors="replace")


def _beacon(way: str, *, t: int) -> dict:
    x = _get(BEACON.format(way, t))
    ts, out = re.search(r"<timeStamp>(\d{10})</timeStamp>", x), re.search(r"<outputValue>([0-9A-F]{128})<", x)
    if not (ts and out):
        raise SystemExit(f"beacon {way} {t}: unexpected shape")
    return {"source": f"beacon {way}", "at": t, "time": int(ts.group(1)), "value": out.group(1)}


def _blocks(t: int) -> list[dict]:
    head = json.loads(_get(f"{CHAIN}/v1/mining/blocks/timestamp/{t}"))
    h, first = int(head["height"]), str(head["hash"])
    nxt = _get(f"{CHAIN}/block-height/{h + 1}").strip()
    for v in (first, nxt):
        if not HEX["block"].fullmatch(v):
            raise SystemExit(f"block near {t}: unexpected shape")
    return [
        {"source": "block before", "at": t, "height": h, "value": first},
        {"source": "block after", "at": t, "height": h + 1, "value": nxt},
    ]


def stage_fetch() -> None:
    """Fetch the beacon and block records around the dated artefacts and save them."""
    rows = [r for t in TIMES for r in (_beacon("previous", t=t), _beacon("next", t=t), *_blocks(t))]
    RECORDS.write_text(json.dumps(rows, indent=1))
    print(f"records {len(rows)}; distinct values {len({r['value'] for r in rows})}", flush=True)


def seeds() -> list[tuple[str, bytes]]:
    """Each distinct value as its hex text and as raw bytes; values are re-checked against their shape on load."""
    out: dict[str, tuple[str, bytes]] = {}
    for r in json.loads(RECORDS.read_text()):
        v = str(r["value"])
        if not HEX["beacon" if r["source"].startswith("beacon") else "block"].fullmatch(v):
            raise SystemExit(f"record {r['source']} {r['at']}: bad value")
        tag = f"{r['source']} {r['at']}"
        out.setdefault(v + "t", (f"{tag} hex", v.encode()))
        out.setdefault(v + "b", (f"{tag} raw", bytes.fromhex(v)))
    return list(out.values())


def hash_work(item: tuple[str, bytes]) -> list[tuple]:
    """Search every head and its null with the SHA-512 streams of one seed."""
    tag, seed = item
    rows = []
    for name, k in d2.keys(seed):
        if name.startswith("sha512 "):
            for i, c, cn in d2.CIPHERS:
                sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
                scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
                rows.append((sc, scn, f"{tag} {name}", i, desc))
    return rows


def word_streams() -> dict[str, np.ndarray]:
    """Return the wamerican running keys spelt greedily and by the converter."""
    words = [w.upper() for w in WAMERICAN.read_text(encoding="utf-8").split()]
    greedy = [r for w in words for r in runes(re.sub(r"[^A-Z]", "", w))]
    conv = [0 if r == r264.C else r for w in words for r in runes(re.sub(r"[^A-Z]", "", re.sub(r"[VZ]", "F", w)))]
    return {"wamerican, greedy": np.array(greedy), "wamerican, converter": np.array(conv)}


def rand_streams() -> dict[str, np.ndarray]:
    """The million digits in table order: one digit per rune, two-digit pairs mod 29, and pairs under 87 mod 29."""
    lines = RAND.read_text(encoding="ascii").splitlines()
    if len(lines) != 20_000 or any(not re.fullmatch(r"\d{5}( +\d{5}){10} *", ln) for ln in lines):
        raise SystemExit("digits file: unexpected shape")
    d = np.array([int(c) for ln in lines for c in "".join(ln.split()[1:])])
    pairs = d[0::2] * 10 + d[1::2]
    return {"RAND digits": d, "RAND pairs mod": pairs % lp.N, "RAND pairs reject": pairs[pairs < 87] % lp.N}


def stage_rand() -> None:
    """Run the RAND pad control and, unless control-only, the RAND search."""
    ss = rand_streams()
    k = ss["RAND pairs reject"]
    ctrl = r264.search(c=k1.encipher(plain=r264.PLAIN[3][: d2.HEAD], k=k, off=100_000), k=k, model=r264.HELD)[0]
    print(f"streams { ({n: len(v) for n, v in ss.items()}) }; control {ctrl:.3f}", flush=True)
    if os.environ.get("CONTROL_ONLY"):
        return
    rules_clean("531")
    jobs = [(n, s, i, c, cn) for n, s in ss.items() for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(_word_work, jobs))
    k1.report(label=f"#531 RAND's digits as a pad, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


def controls() -> tuple[float, float]:
    """A planted head for each family: wamerican at offset 1,000,000, and a SHA-512 counter key from a held seed."""
    k = word_streams()["wamerican, greedy"]
    words = r264.search(c=k1.encipher(plain=r264.PLAIN[3][: d2.HEAD], k=k, off=1_000_000), k=k, model=r264.HELD)[0]
    seed = seeds()[0][1]
    kh = dict(d2.keys(seed))["sha512 counter reject"]
    out, j = [], 5
    for pr in r264.PLAIN[3][: d2.HEAD]:
        c = (pr + kh[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + kh[j]) % lp.N
            j += 1
        out.append(c)
    return words, d2.best_over(out, k=kh, model=r264.HELD)[0]


def _word_work(item: tuple) -> tuple:
    name, k, i, c, cn = item
    real, desc = r264.search(c=c, k=k, model=d2.MODEL)
    null, _ = r264.search(c=cn, k=k, model=d2.MODEL)
    return real, null, name, i, desc


def main() -> None:
    """Dispatch the fetch, control, real and rand stages."""
    stage = os.environ["STAGE"]
    if stage == "fetch":
        stage_fetch()
        return
    if stage == "rand":
        stage_rand()
        return
    if stage == "control":
        w, h = controls()
        print(f"controls: wamerican {w:.3f}, SHA-512 {h:.3f}; seeds {len(seeds())}", flush=True)
        return
    rules_clean("531")
    w, h = controls()
    ss = word_streams()
    print(f"python {sys.version.split()[0]}; streams { ({n: len(v) for n, v in ss.items()}) }", flush=True)
    jobs = [(n, s, i, c, cn) for n, s in ss.items() for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        words = list(pool.map(_word_work, jobs))
        hashed = [r for rs in pool.map(hash_work, seeds()) for r in rs]
    k1.report(label=f"#531 wamerican as running key, skip rule ({len(words)} searches)", rows=words, ctrl=w)
    k1.report(label=f"#531 beacon and block hashes by SHA-512 ({len(hashed)} searches)", rows=hashed, ctrl=h)


if __name__ == "__main__":
    main()
