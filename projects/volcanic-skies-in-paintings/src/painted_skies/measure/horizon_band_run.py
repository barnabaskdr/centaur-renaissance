"""Run the frozen horizon_band.main on SOURCE, retrying a curl transport failure (TLS reset, timeout) before it.
The frozen get treats only HTTP 429 as transient, so one dropped connection ended the 7 December run at 6,101
of 13,905; the URLs, measure and output are unchanged, and paintings already measured are skipped."""

import subprocess
import sys
import time

from painted_skies.measure import horizon_band

frozen_get = horizon_band.get


def get(url: str) -> bytes | None:
    """Fetch through the frozen get, waiting and retrying up to five times when curl itself fails."""
    for attempt in range(5):
        try:
            return frozen_get(url=url)
        except subprocess.CalledProcessError as err:
            print(f"  curl exit {err.returncode}, retry {attempt + 1} in 60 s", flush=True)
            time.sleep(60)
    return frozen_get(url=url)


horizon_band.get = get  # ty: ignore[invalid-assignment]  # same signature; ty refuses replacing a def
horizon_band.main(source=sys.argv[1])
