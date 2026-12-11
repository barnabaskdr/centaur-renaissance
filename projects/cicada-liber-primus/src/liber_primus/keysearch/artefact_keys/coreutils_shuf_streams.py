"""Round #547: coreutils `shuf -r -i LO-HI --random-source=FILE` keystreams over 3301's byte files (#006.4) and the
held key texts, from Homebrew's coreutils binary, so the rejection mapping is the tool's own. #006.4's prefilter and
skip beam over offsets to 64 KiB, both signs, on 200-rune heads. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.coreutils_shuf_streams
"""

import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

SHUF = "/opt/homebrew/bin/gshuf"
COUNT = e4.SPAN + 3 * d2.HEAD
RANGES = ("0-28", "1-29")


def shuf(path: Path, lo_hi: str) -> np.ndarray:
    """gshuf exits 1 at the source's end of file after printing what it drew; the drawn prefix is the stream."""
    out = subprocess.run(
        [SHUF, "-r", "-n", str(COUNT), "-i", lo_hi, f"--random-source={path}"], capture_output=True, text=True
    )
    if out.returncode and "end of file" not in out.stderr:
        raise RuntimeError(out.stderr)
    return np.array([int(x) for x in out.stdout.split()], dtype=np.int64) % lp.N


def sources(tmp: Path) -> dict[str, Path]:
    """Write each byte file to a temporary path and return the paths by name."""
    out = {}
    for name, b in e4.byte_files().items():
        p = tmp / f"{len(out):03d}.bin"
        p.write_bytes(b)
        out[name] = p
    for p in sorted((lp.RAW / "keytexts").iterdir()):
        if p.is_file():
            out[f"keytexts/{p.name}"] = p
    return out


def streams() -> dict[str, np.ndarray]:
    """Return the shuf key streams of every source and range that are long enough to search."""
    with tempfile.TemporaryDirectory() as tmp:
        src = sources(Path(tmp))
        return {f"{n} -i {r}": k for n, p in src.items() for r in RANGES if len(k := shuf(p, r)) > e4.PRE + d2.HEAD}


def work(job: tuple[str, np.ndarray]) -> list[tuple]:
    """Search every head and its null with one shuf stream and return the best scores."""
    name, k = job
    out = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c, k, d2.MODEL)
        null, _ = e4.search(cn, k, d2.MODEL)
        out.append((real, null, name, i, desc))
    return out


def control(ks: dict[str, np.ndarray]) -> None:
    """Plant two shuf-keyed heads and check the search recovers them."""
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name, off in (("wisdom -i 0-28", 1234), ("keytexts/geb.txt -i 1-29", 40000)):
        k, out, j = ks[name], [], off
        for pr in d2.plain[3][: d2.HEAD]:
            c = (pr + k[j]) % lp.N
            j += 1
            if out and c == out[-1] and avoid.RNG.random() < 0.81:
                c = (pr + k[j]) % lp.N
                j += 1
            out.append(int(c))
        sc, desc = e4.search(out, k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:24]}); hit {sc >= d2.HIT}", flush=True)


def main() -> None:
    """Build the streams, run the control and, at the real stage, the search."""
    stage = os.environ["STAGE"]
    ks = streams()
    print(f"streams {len(ks)}; shortest {min(map(len, ks.values()))}; offsets <= {e4.SPAN}", flush=True)
    control(ks)
    if stage != "real":
        return
    rules_clean("547")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ks.items())) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, real hits {(real >= d2.HIT).sum()}"
    )
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
