"""Roadmap #005.3: when 3301 signed. Each armoured signature in the archived texts goes through `gpg --list-packets`
(no key or trust needed) for its creation time and key ID; they are deduplicated by signature and tallied by UTC
hour and weekday. Only aggregates are printed.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.image_files.signature_times
"""

import re
import subprocess
import tempfile
from collections import Counter
from datetime import UTC, datetime

from liber_primus.core import gematria as lp

ROOTS = [lp.RAW / "cicada3301", lp.RAW / "iddqd"]
BLOCK = re.compile(r"-----BEGIN PGP SIGNED MESSAGE-----.*?-----END PGP SIGNATURE-----", re.S)
KEY = "181F01E57A35090F"


def blocks() -> dict[str, str]:
    """Return the armoured signature blocks found in the archived texts, keyed by source."""
    out: dict[str, str] = {}
    for root in ROOTS:
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.stat().st_size < 5_000_000:
                text = f.read_text(errors="replace")
                for b in BLOCK.findall(text.replace("<br>", "").replace("&gt;", ">")):
                    if "-----BEGIN PGP SIGNATURE-----" not in b:
                        continue
                    sig = b[b.rindex("-----BEGIN PGP SIGNATURE-----") :]
                    body = re.sub(r"(?m)^(Version|Comment):.*\n", "", sig)
                    out.setdefault(re.sub(r"\s+", "", body), sig)
    return out


def created(sig: str, *, home: str) -> tuple[datetime, str] | None:
    """Return the creation time and key ID of a signature from gpg --list-packets, or None."""
    r = subprocess.run(
        ["gpg", "--homedir", home, "--list-packets"], input=sig.encode(), capture_output=True, check=False
    )
    m = re.search(r"keyid ([0-9A-F]{16})\s+version \d, created (\d+)", r.stdout.decode(errors="replace"))
    return (datetime.fromtimestamp(int(m.group(2)), tz=UTC), m.group(1)) if m else None


def main() -> None:
    """Tally the signature creation times by UTC hour and weekday and print the aggregates."""
    found = blocks()
    with tempfile.TemporaryDirectory() as home:
        times = [t for b in found.values() if (t := created(sig=b, home=home))]
    keys = Counter(k for _, k in times)
    ours = sorted(t for t, k in times if k == KEY)
    print(f"clearsigned blocks, deduplicated by signature: {len(found)}; parsed: {len(times)}; key IDs {dict(keys)}")
    print(f"signatures by {KEY}: {len(ours)}; distinct signing days {len({t.date() for t in ours})}")
    print("by year:", dict(Counter(t.year for t in ours)))
    hours = Counter(t.hour for t in ours)
    print("UTC hour:", " ".join(f"{h:02d}:{hours.get(h, 0)}" for h in range(24)))
    days = Counter(t.strftime("%a") for t in ours)
    print("weekday (UTC):", {d: days.get(d, 0) for d in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")})
    by_day = Counter(t.date() for t in ours)
    print(
        f"signatures per signing day: max {max(by_day.values())}, days with one {sum(v == 1 for v in by_day.values())}"
    )
    # A 6-hour window with the fewest signatures, counting each signing day once, is the likeliest sleep window.
    first = {}
    for t in ours:
        first.setdefault(t.date(), t)
    dh = Counter(t.hour for t in first.values())
    quiet = min(range(24), key=lambda h: sum(dh.get((h + i) % 24, 0) for i in range(6)))
    print(f"first signature per day by UTC hour: {' '.join(f'{h:02d}:{dh.get(h, 0)}' for h in range(24))}")
    print(
        f"quietest 6-hour UTC window (per signing day): {quiet:02d}:00–{(quiet + 6) % 24:02d}:00, "
        f"{sum(dh.get((quiet + i) % 24, 0) for i in range(6))} of {len(first)} days"
    )


if __name__ == "__main__":
    main()
