"""Submit, poll and fetch an IPUMS USA full-count extract through the IPUMS API (v2), key from IPUMS_API_KEY.
Arguments: submit SAMPLE [EXTRA,VARS] | status N | fetch N   (fetch writes the data file to dl/, resumably)"""

import json
import os
import subprocess
import sys
from pathlib import Path

API = "https://api.ipums.org/extracts"
Q = "collection=usa&version=2"
# Person records: household serial, links to mother and father, stepparent flags; extracts 3+ add ENUMDIST and flags.
VARIABLES = [
    "SERIAL",
    "PERNUM",
    "RELATE",
    "SEX",
    "AGE",
    "MOMLOC",
    "POPLOC",
    "STEPMOM",
    "STEPPOP",
    "NCHILD",
    "STATEFIP",
    "ENUMDIST",
]
NO_ENUMDIST = {"us1850c", "us1860c", "us1870c", "us1950b"}  # IPUMS releases no ENUMDIST; the county stands in
FLAGGED = {"SEX", "AGE"}  # IPUMS adds QSEX and QAGE, non-zero where it allocated the value
DL = Path(__file__).resolve().parents[2] / "dl"


def call(*args: str) -> dict:
    """Call the IPUMS API through curl with the given arguments and return its JSON body."""
    auth = f"Authorization: {os.environ['IPUMS_API_KEY']}"
    head = ["curl", "-sS", "-w", "\n%{http_code}", "-H", auth, "-H", "Content-Type: application/json"]
    r = subprocess.run([*head, *args], capture_output=True, check=True)
    body, code = r.stdout.decode().rsplit("\n", 1)
    if not code.startswith("2"):
        raise RuntimeError(f"IPUMS API {code}: {body[:300]}")
    return json.loads(body)


def submit(sample: str, extra: str = "") -> None:
    """Submit a rectangular CSV extract of VARIABLES, plus any comma-separated extras, for one sample."""
    variables = [("COUNTYICP" if v == "ENUMDIST" and sample in NO_ENUMDIST else v) for v in VARIABLES]
    variables += [v for v in extra.split(",") if v]
    body = {
        "description": f"boy-girl sequences, {sample}",
        "dataStructure": {"rectangular": {"on": "P"}},
        "dataFormat": "csv",
        "samples": {sample: {}},
        "variables": {v: {"dataQualityFlags": v in FLAGGED} for v in variables},
    }
    print(json.dumps(call("-X", "POST", f"{API}?{Q}", "-d", json.dumps(body)), indent=1))


def status(n: str) -> None:
    """Print an extract's status and its download links."""
    d = call(f"{API}/{n}?{Q}")
    print(d["status"], json.dumps(d.get("downloadLinks", {}), indent=1))


def fetch(n: str) -> None:
    """Download an extract's data file and codebook into dl/, resuming a partial file."""
    links = call(f"{API}/{n}?{Q}")["downloadLinks"]
    DL.mkdir(exist_ok=True)
    auth = f"Authorization: {os.environ['IPUMS_API_KEY']}"
    for key in ("basicCodebook", "data"):
        url = links[key]["url"]
        out = DL / url.rsplit("/", 1)[1]
        subprocess.run(["curl", "-sfL", "-C", "-", "-H", auth, "-o", str(out), url], check=True)
        print(f"✅ {out} {out.stat().st_size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    {"submit": submit, "status": status, "fetch": fetch}[sys.argv[1]](*sys.argv[2:])
