"""Fetch Az Időjárás's issues for a span of volumes from met.hu and list the PDF pages that mention a fireball.
The text layer is OCR with stray spaces inside words, so terms are matched on page text with spaces removed.
Usage: idojaras_fireball_pages.py FIRST_VOL LAST_VOL PDF_DIR OUT_TSV
"""

import csv
import re
import subprocess
import sys
import time
from pathlib import Path

from httpx import Client

SITE = "https://www.met.hu"
INDEX = SITE + "/ismeret-tar/kiadvanyok/idojaras/index.php"
PDF = re.compile(r"/downloads\.php\?fn=/metadmin/newspaper/[\w/]+-idojaras-(vol\d+-no[\d-]+)\.pdf")
TERMS = re.compile(r"tűzgömb|tüzgömb|tűzgolyó|hullócsillag|meteorit|meteorhull|meteorkő|meteorrobb|bolid", flags=re.I)


def _pdfs(client: Client, *, vol: int) -> list[tuple[str, str]]:
    found = []
    for issue in sorted(set(re.findall(r"index\.php\?id=(\d+)", client.get(INDEX, params={"vol": vol}).text))):
        time.sleep(1)
        if m := PDF.search(client.get(INDEX, params={"id": issue}).text):
            found.append((m.group(1), SITE + m.group(0)))
    return found


def main() -> None:
    """Download missing issues and write one row per page with a fireball term."""
    first, last, pdf_dir, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    pdf_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with Client(timeout=300, follow_redirects=True) as client:
        for vol in range(first, last + 1):
            for name, url in _pdfs(client=client, vol=vol):
                path = pdf_dir / f"{name}.pdf"
                if not path.exists():
                    path.write_bytes(client.get(url).content)
                    time.sleep(1)
                text = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=True).stdout
                for page, body in enumerate(text.split("\f"), start=1):
                    terms = sorted({t.lower() for t in TERMS.findall(body.replace(" ", ""))})
                    if terms:
                        rows.append((name, page, ",".join(terms), url))
            print(f"vol {vol}: {len(rows)} pages so far")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(("issue", "pdf_page", "terms", "url"))
        w.writerows(rows)


if __name__ == "__main__":
    main()
