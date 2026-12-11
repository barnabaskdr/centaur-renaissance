"""Rebuild data/: the 2016 golden JSON, the 2016H luminosity table and the
DoubleMuon 2016H file list from CERN Open Data, then both skims over HTTPS range reads of the 28 NanoAOD files
(46 GB read, nothing kept). The skims resume per file and rerun up to PASSES times; data/manifest.yaml's sha256 rows
check the three text inputs."""

import http.client
import json
import sys
import urllib.request
from pathlib import Path

from muon_pair_anomaly.skims import displaced_pair_skim as skim_displaced
from muon_pair_anomaly.skims import tight_pair_skim as skim

API = "https://opendata.cern.ch/api/records/"
EOS = "https://opendata.cern.ch/eos/opendata/cms/"
TEXT = {
    skim.GOLDEN: "validated-runs/2016/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt",
    Path("dl/data/Run2016Hlumi.txt"): "luminosity/2016/Run2016Hlumi.txt",
}
PASSES = 5  # the portal drops connections often enough that one pass of 56 files rarely ends clean
FILE_LIST_RECORD = 30555  # DoubleMuon Run2016H UL2016_MiniAODv2_NanoAODv9-v1


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as reply:
        return reply.read()


def _file_list() -> str:
    record = json.loads(_get(f"{API}{FILE_LIST_RECORD}"))
    files = [f for index in record["metadata"]["_file_indices"] for f in index["files"]]
    return "".join(
        f"{f['uri'].replace('root://eospublic.cern.ch//eos/opendata/cms/', EOS)} {f['size']}\n" for f in files
    )


def main() -> None:
    """Fetch the text inputs, then run both skims with four files at once."""
    skim.OUT.parent.resolve().mkdir(parents=True, exist_ok=True)  # data/ is a link into refdata/
    for path, rel in TEXT.items():
        if not path.exists():
            path.write_bytes(_get(EOS + rel))
    if not skim.FILES.exists():
        skim.FILES.write_text(_file_list())
    sys.argv[1:] = ["4"]
    for attempt in range(PASSES):
        try:
            skim.main()
            skim_displaced.main()
            return
        except (OSError, http.client.HTTPException) as err:  # each skim resumes per file, so a rerun loses nothing
            if attempt == PASSES - 1:
                raise
            print(f"rerun after {err}", flush=True)


if __name__ == "__main__":
    main()
