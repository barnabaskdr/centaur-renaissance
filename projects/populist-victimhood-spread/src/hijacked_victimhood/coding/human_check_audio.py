"""Read the human coding page's speeches aloud offline: Kokoro-82M (Apache-2.0) on MLX speaks each speech's own-words
paragraphs (human_check.py `turns`), joined into one AAC file per speech, with each paragraph's start time for the page.
Needs Homebrew espeak-ng for unknown words. Arguments: OUT_DIR (then human_check.py page OUT_DIR)"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load

from hijacked_victimhood.coding.human_check import packet_speeches

MODEL, VOICE, LANG = "prince-canuma/Kokoro-82M", "am_michael", "a"
GAP_S, SKIP_S = 0.35, 0.7  # silence between the leader's paragraphs; longer where others' turns were skipped
# misaki loads espeakng-loader, whose wheel points at its CI build path; these send espeak to Homebrew instead.
MLX_CACHE_BYTES = 1 << 30  # an uncapped MLX buffer cache grew through a long run and froze the Mac on 2026-11-24
ESPEAK = {
    "PHONEMIZER_ESPEAK_LIBRARY": "/opt/homebrew/lib/libespeak-ng.dylib",
    "ESPEAK_DATA_PATH": "/opt/homebrew/share/espeak-ng-data",
}


def main(out: Path) -> None:
    """Write OUT/audio/{n}.m4a and OUT/audio/timing.json (per speech, each paragraph's start in seconds or null)."""
    os.environ.update(ESPEAK)
    mx.set_cache_limit(MLX_CACHE_BYTES)
    model = load(model_path=MODEL)
    rate = model.sample_rate
    (out / "audio").mkdir(exist_ok=True)
    done = out / "audio" / "timing.json"
    timing = json.loads(done.read_text()) if done.exists() else {}
    for s in packet_speeches(out)[1]:
        if str(s["n"]) in timing:
            continue
        chunks, starts, at, skipped = [], [], 0.0, False
        for p in s["paras"]:
            text = re.sub(r"—+", ", ", p["t"]).strip()
            if p["other"] or not text:
                starts.append(None)
                skipped = True
                continue
            if chunks:
                pause = np.zeros(int(rate * (SKIP_S if skipped else GAP_S)), dtype=np.float32)
                chunks.append(pause)
                at += len(pause) / rate
            starts.append(round(at, 2))
            for r in model.generate(text=text, voice=VOICE, lang_code=LANG, speed=1.0):
                a = np.asarray(r.audio, dtype=np.float32)
                chunks.append(a)
                at += len(a) / rate
            mx.clear_cache()
            skipped = False
        pcm = (np.clip(np.concatenate(chunks), -1, 1) * 32767).astype("<i2").tobytes()
        ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "-"]
        subprocess.run(
            [*ffmpeg, "-c:a", "aac", "-b:a", "48k", str(out / "audio" / f"{s['n']}.m4a")], input=pcm, check=True
        )
        timing[str(s["n"])] = starts
        done.write_text(json.dumps(timing))  # per speech, so a rerun resumes after the last finished one
        print(f"🔊 speech {s['n']}: {at / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(out=Path(sys.argv[1]))
