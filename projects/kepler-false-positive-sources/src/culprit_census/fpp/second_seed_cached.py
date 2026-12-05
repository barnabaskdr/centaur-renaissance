"""Run second_seed with MAST's TIC and pixel-file searches retried and cached on disk under a file lock, so the ten
family processes of one KOI make one set of MAST calls between them. The fit, its inputs and its seed are unchanged.
Arguments: as second_seed"""

import fcntl
import hashlib
import os
import pickle
import runpy
import time
import urllib.error
from collections.abc import Callable

import lightkurve
import requests
from astroquery.exceptions import RemoteServiceError
from astroquery.mast import Catalogs

from culprit_census.fpp import triceratops_fpp as fpp

TRIES, WAIT_S = 5, 60  # MAST failed every family at once on 2026-11-16 and answered in about a second the next day
TRANSIENT = (TimeoutError, RemoteServiceError, ConnectionError, requests.RequestException, urllib.error.URLError)


def _retry(call: Callable, *, args: tuple, kwargs: dict) -> object:
    for attempt in range(TRIES - 1):
        try:
            return call(*args, **kwargs)
        except TRANSIENT:
            time.sleep(WAIT_S * 2**attempt)
    return call(*args, **kwargs)


def _cached(name: str, *, call: Callable) -> Callable:
    def wrapped(*args, **kwargs) -> object:
        key = hashlib.sha256(repr((name, args, sorted(kwargs.items()))).encode()).hexdigest()[:24]
        path = os.path.join(fpp.WORK, "mast_cache", f"{key}.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(f"{path}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    return pickle.load(f)
            result = _retry(call=call, args=args, kwargs=kwargs)
            with open(f"{path}.part", "wb") as f:
                pickle.dump(result, f)
            os.replace(f"{path}.part", path)
            return result

    return wrapped


if __name__ == "__main__":
    for method in ("query_region", "query_object"):
        setattr(Catalogs, method, _cached(name=method, call=getattr(Catalogs, method)))
    lightkurve.search_targetpixelfile = _cached(name="tpf", call=lightkurve.search_targetpixelfile)
    runpy.run_module("culprit_census.fpp.second_seed", run_name="__main__")
