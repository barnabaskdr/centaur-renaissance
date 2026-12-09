"""Fetch the 28 speeches in Annex 1 of Barton Hronešová and Kreiss (2024) into out/anchor/ (probe.md).
Orbán from Wayback copies of the annex's abouthungary links; Trump from APP or Rev.com (Wayback), since Factbase
now loads transcripts by script, and DT10 from CBN's one-segment transcript. Arguments: none"""

import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path("out/anchor")
UA = {"User-Agent": "Mozilla/5.0 (research probe)"}
AH = "abouthungary.hu/speeches-and-remarks/"
APP = "https://www.presidency.ucsb.edu/documents/"
REV = "https://web.archive.org/web/2021id_/https://www.rev.com/blog/transcripts/donald-trump-"
# label: (url, note); the annex's own link wins where its description disagrees (VO7, DT15)
ANNEX = {
    "VO1": (AH + "speech-given-by-prime-minister-viktor-orban-after-swearing-his-prime-ministerial-oath", ""),
    "VO2": (AH + "speech-by-prime-minister-viktor-orban-following-the-election-victory-of-fidesz-kdnp", ""),
    "VO3": (AH + "prime-minister-viktor-orbans-speech-in-parliament-before-the-start-of-daily-business", ""),
    "VO4": (AH + "orban-viktors-ceremonial-speech-on-the-170th-anniversary-of-the-hungarian-revolution-of-1848", ""),
    "VO5": (AH + "prime-minister-viktor-orban-on-the-kossuth-radio-programme-good-morning-hungary", ""),
    "VO6": (AH + "prime-minister-viktor-orbans-speech-at-the-annual-meeting-of-the-hungarian-seniors-council", ""),
    "VO7": ("abouthungary.hu/prime-minister/prime-minister-viktor-orbans-speech-at-the-29th-balvanyos-summer-open-"
            "university-and-student-camp", "annex describes the 31st (2022) camp but links the 29th (2018)"),
    "VO8": (AH + "prime-minister-viktor-orban-on-the-kossuth-radio-programme-good-morning-hungary-61eeac07e1628", ""),
    "VO9": (AH + "samizdat-no-11", ""),
    "VO10": (AH + "samizdat-no-12", ""),
    "VO11": (AH + "prime-minister-viktor-orban-on-the-kossuth-radio-programme-sunday-news-6124aa853e1cb", ""),
    "VO12": (AH + "speech-by-prime-minister-viktor-orban-at-the-opening-ceremony-for-the-section-of-the-m30-motorway-"
             "linking-miskolc-and-tornyosnemeti", ""),
    "VO13": (AH + "samizdat-no-10", ""),
    "DT1": (APP + "inaugural-address-14", ""),
    "DT2": (REV + "rally-speech-transcript-allentown-pa-october-26", ""),
    "DT3": (REV + "campaign-rally-greenville-nc-transcript-october-15", ""),
    "DT4": (APP + "remarks-supporters-minneapolis-minnesota", ""),
    "DT5": (APP + "presidential-debate-belmont-university-nashville-tennessee-0", "debate: Biden and moderator too"),
    "DT6": (APP + "remarks-black-voices-for-trump-rally-atlanta-georgia", ""),
    "DT7": (APP + "remarks-white-house-conference-american-history", ""),
    "DT8": (APP + "remarks-keep-america-great-rally-phoenix-arizona", ""),
    "DT9": (APP + "remarks-white-house-coronavirus-task-force-press-briefing-31", "briefing: other speakers too"),
    "DT10": ("https://www2.cbn.com/news/politics/cbn-news-asks-president-trump-did-god-pick-you-such-time",
             "CBN publishes one segment of the interview, not the whole"),
    "DT11": (APP + "remarks-campaign-rally-prior-the-georgia-state-senate-election-runoff-valdosta-georgia", ""),
    "DT12": (REV + "rally-speech-transcript-pensacola-fl-october-23", ""),
    "DT13": (REV + "rally-speech-transcript-macomb-county-mi-november-1", ""),
    "DT14": (APP + "remarks-independence-day-celebration-the-mount-rushmore-national-memorial-keystone-south", ""),
    "DT15": (REV + "rally-speech-transcript-montoursville-pa-october-31",
             "annex describes Reading, PA but links Montoursville, PA, the same day"),
}  # fmt: skip


def _get(url: str) -> str:
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return r.read().decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError) as err:
            print(f"⚠️ retry {url}: {err}", file=sys.stderr)
            time.sleep(10 * (i + 1))
    return ""


def _text(page: str) -> str:
    page = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)
    paras = [
        html.unescape(re.sub(r"<[^>]+>", " ", p)) for p in re.findall(r"<p[^>]*>(.*?)</p>", page, flags=re.S | re.I)
    ]
    paras = [re.sub(r"\s+", " ", p).strip() for p in paras]
    return "\n\n".join(p for p in paras if len(p) > 40)


def main() -> None:
    """Fetch each annex speech once, keep its paragraphs, and write an index with lengths and notes."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, (url, note) in ANNEX.items():
        f = OUT / f"{label}.txt"
        if not f.exists():
            src = f"https://web.archive.org/web/2024id_/https://{url}" if url.startswith("abouthungary") else url
            txt = _text(_get(src))
            if txt:
                f.write_text(f"{url}\n\n{txt}")
            time.sleep(1)
        chars = len(f.read_text()) if f.exists() else 0
        rows.append({"label": label, "url": url, "chars": chars, "note": note})
        print(label, chars, note, file=sys.stderr)
    (OUT / "index.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
