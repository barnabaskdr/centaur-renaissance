"""Fetch the 20-speech probe sample: Orbán via Wayback, Trump via APP, Erdoğan via tccb.gov.tr, Putin via
en.kremlin.ru.
Arguments: ROOT   (the probe folder)"""

import html
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(sys.argv[1])
DL = ROOT / "dl"
OUT = ROOT / "out" / "texts"
OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research probe)"}

KNOWN = {
    "VO1": "abouthungary.hu/speeches-and-remarks/speech-given-by-prime-minister-viktor-orban-after-swearing-his-prime-ministerial-oath",
    "VO4": "abouthungary.hu/speeches-and-remarks/orban-viktors-ceremonial-speech-on-the-170th-anniversary-of-the-hungarian-revolution-of-1848",
    "VO9": "abouthungary.hu/speeches-and-remarks/samizdat-no-11",
    "VO12": "abouthungary.hu/speeches-and-remarks/speech-by-prime-minister-viktor-orban-at-the-opening-ceremony-for-the-section-of-the-m30-motorway-linking-miskolc-and-tornyosnemeti",
}


def get(url: str, tries: int = 3) -> str:
    """Return the page at url, retrying with backoff, or an empty string."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            print("retry", url, e, file=sys.stderr)
            time.sleep(5 * (i + 1))
    return ""


def text_of(page: str) -> str:
    """Return a page's paragraph text without scripts, navigation or short lines."""
    page = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)
    paras = re.findall(r"<p[^>]*>(.*?)</p>", page, flags=re.S | re.I)
    paras = [html.unescape(re.sub(r"<[^>]+>", " ", p)) for p in paras]
    paras = [re.sub(r"\s+", " ", p).strip() for p in paras]
    return "\n\n".join(p for p in paras if len(p) > 40)


def wayback(path: str) -> str:
    """Return Wayback's 2024 raw capture of path."""
    return get(f"https://web.archive.org/web/2024id_/https://{path}")


def main() -> None:
    """Fetch the seeded sample of each leader's speeches and write their texts."""
    rng = random.Random(20261021)
    sample = []
    for label, path in KNOWN.items():
        sample.append(("orban", label, "https://" + path, wayback(path)))
    pool = [
        u for u in (DL / "ah_urls.txt").read_text().split() if "speeches-and-remarks/" in u and u not in KNOWN.values()
    ]
    for path in rng.sample(pool, 4):
        sample.append(("orban", "random", "https://" + path, wayback(path)))
    app = [
        ("DT1", "https://www.presidency.ucsb.edu/documents/inaugural-address-14"),
    ]
    for label, url in app:
        sample.append(("trump", label, url, get(url)))
    for kind in ["trump", "erdogan", "putin"]:
        for url in (DL / f"{kind}_urls.txt").read_text().split():
            sample.append((kind, "random", url, get(url)))
            time.sleep(1)
    rows = []
    for i, (leader, label, url, page) in enumerate(sample):
        txt = text_of(page)
        f = OUT / f"{i:02d}-{leader}.txt"
        f.write_text(f"{url}\n\n{txt}")
        rows.append({"i": i, "leader": leader, "label": label, "url": url, "chars": len(txt)})
        print(i, leader, label, len(txt), url)
    (ROOT / "out" / "sample.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
