"""Skim DoubleMuon Run2016G NanoAOD (record 30522) with the frozen displaced-pair skim unchanged, into its own folder,
for the 2016G test the 2016H calibration freeze is applied to. Prints only file and pair counts, so 2016G stays blind;
`run2016g_displaced_skim.py N` runs N files at once."""

import json
import urllib.request
from pathlib import Path

from muon_pair_anomaly.skims import displaced_pair_skim as skim
from muon_pair_anomaly.skims import fetch

RECORD = 30522  # /DoubleMuon/Run2016G-UL2016_MiniAODv2_NanoAODv9-v2/NANOAOD
FILES = Path("dl/data/doublemuon_2016G_files.txt")


def main() -> None:
    """Write the 2016G file list once, then run the frozen skim over it into dl/data/skim_disp2_2016G."""
    if not FILES.exists():
        with urllib.request.urlopen(f"{fetch.API}{RECORD}", timeout=120) as reply:
            record = json.loads(reply.read())
        files = [f for index in record["metadata"]["_file_indices"] for f in index["files"]]
        FILES.write_text(
            "".join(
                f"{f['uri'].replace('root://eospublic.cern.ch//eos/opendata/cms/', fetch.EOS)} {f['size']}\n"
                for f in files
            )
        )
    skim.FILES = FILES
    skim.OUT = Path("dl/data/skim_disp2_2016G")
    skim.main()


if __name__ == "__main__":
    main()
