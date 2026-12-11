"""Round #367: the tracked melodies of 3301's two tracks (The Instar Emergence, 2013; Interconnectedness, 2014) as
repeating keys under the skip and F rules: MIDI notes at all 29 shifts, intervals and durations.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.track_melodies
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

TRACKS = {
    "Instar": lp.RAW / "iddqd/2013/02/761.MP3",
    "Interconnectedness": lp.RAW / "iddqd/2014/05/3301 - Interconnectedness.mp3",
}
SR, HOP, MIN_FRAMES, SLIPS = 22050, 512, 4, 0.05


def notes(path: str) -> tuple[list[int], list[int]]:
    """Return pyin's voiced frames as (MIDI note, frames) runs, dropping runs under MIN_FRAMES (about 93 ms)."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    f0, voiced, _ = librosa.pyin(y, fmin=65.0, fmax=2093.0, sr=SR, hop_length=HOP)
    midi = np.where(voiced, np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0))), -1).astype(int)
    pitch, length = [], []
    start = 0
    for i in range(1, len(midi) + 1):
        if i == len(midi) or midi[i] != midi[start]:
            if midi[start] >= 0 and i - start >= MIN_FRAMES:
                if pitch and pitch[-1] == midi[start]:
                    length[-1] += i - start
                else:
                    pitch.append(int(midi[start]))
                    length.append(i - start)
            start = i
    return pitch, length


def keys(tracks: dict[str, tuple[list[int], list[int]]]) -> dict[str, list[int]]:
    """Return each track repeating keys: notes at 29 shifts, pitch classes, intervals, durations."""
    out = {}
    for name, (pitch, length) in tracks.items():
        for s in range(lp.N):
            out[f"{name} notes +{s}"] = [(p + s) % lp.N for p in pitch]
        out[f"{name} pitch class"] = [p % 12 for p in pitch]
        out[f"{name} intervals"] = [(b - a) % lp.N for a, b in itertools.pairwise(pitch)]
        out[f"{name} frames"] = [n % lp.N for n in length]
        unit = np.median(length)
        out[f"{name} note values"] = [round(n / unit) % lp.N for n in length]
    return out


def main() -> None:
    """Read the track notes, run the controls and search every melody key on the heads and copies."""
    tracks = {n: notes(str(p)) for n, p in TRACKS.items()}
    sizes = {n: (len(a), min(a), max(a), int(np.median(b))) for n, (a, b) in tracks.items()}
    print(f"python {sys.version.split()[0]}; notes, low, high, median frames: {sizes}", flush=True)
    ks = keys(tracks)
    rng = np.random.default_rng(367)
    name = "Instar notes +0"
    clean = np.array(ks[name])
    hits = []
    for _ in range(10):
        k = clean.copy()
        slips = rng.random(len(k)) < SLIPS
        k[slips] = rng.integers(0, lp.N, slips.sum())
        s = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
        plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k, off=0)
        hits.append(k1.cyclic_search(c=plant, k=clean.tolist(), model=HELD)[0])
    print(
        f"control, 10 plants under {name} with {SLIPS:.0%} of notes wrong: {sorted(round(h, 3) for h in hits)}",
        flush=True,
    )
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, ks.items()) for r in rs]
        k1.report(label=f"#367 melodies, skip rule ({len(ks)})", rows=rows, ctrl=max(hits))
        rows = [r for rs in pool.map(t21._work_f, ks.items()) for r in rs]
        k1.report(label=f"#367 melodies, F rule ({len(ks)})", rows=rows, ctrl=max(hits))


if __name__ == "__main__":
    main()
