"""Run the frozen non-Magyar press census of docs/census_1884_rule.md and print every hit with its context.
Sources: DIKDA (Slovak, Kramerius 7 OCR), Gazeta Transilvaniei OCR PDFs (Deva and Cluj), ANNO (German, 1884),
and one reachability try each for the Croatian and Serbian libraries. PDFs stream to a temp dir and are not kept.
"""

import html
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from httpx import Client, HTTPError

WINDOW = ("1883-11-01", "1884-04-30")
DIKDA = "https://dikda.snk.sk/search/api/client/v7.0/search"
KRAMERIUS = {
    "K1": "úkaz* AND (nebi OR nebe OR nebo OR nebeský OR nebeskom OR nebeské OR obloh*)",
    "K2": "(červánk* OR žiar* OR zor*) AND (večer* OR ráno OR západ* OR východ*)",
    "K3": "Krakat* OR Sund*",
}
DEVA = "https://bibliotecadeva.ro/periodice/gazetatransilvaniei/1884/{m:02d}/gazeta_transilvaniei_1884_{m:02d}_{n}.pdf"
CLUJ = "https://dspace.bcucluj.ro"
CLUJ_SETS = ("59952", "59953")  # the 1883 and 1884 year collections of Gazeta de Transilvania
R1 = re.compile(
    r"fenomen|ceriu|cerul|amurg|aurora|apus\w* soarelui|lumin\S* ro[sș]|ro[sș]e?[aă]?t[ia]|Krakat|Sunda", re.IGNORECASE
)
ANNO = {
    "H1": "Dämmerungserscheinung* OR Himmelserscheinung* OR Purpurgluth OR Purpurlicht",
    "H2": 'Abendröthe OR Morgenröthe OR Himmelsröthe OR "rothes Licht" OR "rothe Licht"',
}
UNREACHED = ("https://dnc.nsk.hr/", "https://digitalna.bms.rs/")
SAFE = re.compile(r"[^\w\s.,:;()\[\]/|'\"&+?=%#~*-]", flags=re.UNICODE)


def _clean(text: str) -> str:
    return SAFE.sub(" ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def _kramerius(*, client: Client) -> None:
    dates = f"date.min:[{WINDOW[0]}T00:00:00Z TO {WINDOW[1]}T23:59:59Z]"
    for key, query in KRAMERIUS.items():
        start, total = 0, None
        while total is None or start < total:
            params = {
                "q": f"model:page AND text_ocr:({query}) AND {dates}",
                "fl": "pid,root.title,date.min,page.index",
                "rows": 50,
                "start": start,
                "hl": "true",
                "hl.fl": "text_ocr",
                "hl.snippets": 2,
                "hl.fragsize": 120,
            }
            body = client.get(DIKDA, params=params).raise_for_status().json()
            total = int(body["response"]["numFound"])
            if start == 0:
                print(f"step: {key} hits {total}")
            for doc in body["response"]["docs"]:
                pid = doc["pid"]
                print(
                    f"  {key} | {_clean(doc.get('root.title', ''))[:60]} | {doc.get('date.min', '')[:10]} p{doc.get('page.index', '')} | {pid}"
                )
                for frag in body.get("highlighting", {}).get(pid, {}).get("text_ocr", []):
                    print(f"    {_clean(frag)}")
            start += 50


def _pdf_hits(*, client: Client, url: str, label: str, tmp: Path) -> list[str]:
    try:
        response = client.get(url)
    except HTTPError as err:
        return [f"  R1 | {label} | fetch failed: {type(err).__name__}"]
    if response.status_code != 200:
        return []
    target = tmp / f"{abs(hash(url))}.pdf"
    target.write_bytes(response.content)
    text = subprocess.run(["pdftotext", "-layout", str(target), "-"], capture_output=True, text=True).stdout
    target.unlink()
    flat = re.sub(r"\s+", " ", text)
    lines = [f"  R1 | {label} | words {len(flat.split())} | {url}"]
    lines += [f"    {_clean(flat[max(m.start() - 160, 0) : m.end() + 160])}" for m in R1.finditer(flat)]
    return lines


def _cluj_items(*, client: Client) -> list[tuple[str, str]]:
    items = []
    for name in CLUJ_SETS:
        url = f"{CLUJ}/oai/request?verb=ListRecords&metadataPrefix=oai_dc&set=col_123456789_{name}"
        while url:
            page = client.get(url).raise_for_status().text
            for record in re.findall(r"<record>.*?</record>", page, flags=re.S):
                handle = re.search(r"123456789/(\d+)</identifier>", record)
                dates = re.findall(r"<dc:date>(\d{4}-\d{2}-\d{2})", record)
                if handle and dates and WINDOW[0] <= dates[-1] <= WINDOW[1]:
                    items.append((dates[-1], handle.group(1)))
            token = re.search(r"<resumptionToken[^>]*>([^<]+)<", page)
            url = f"{CLUJ}/oai/request?verb=ListRecords&resumptionToken={token.group(1)}" if token else ""
    return sorted(items)


def _gazeta(*, client: Client) -> None:
    jobs = [(DEVA.format(m=m, n=n), f"Gazeta 1884-{m:02d} no. {n}") for m in range(1, 5) for n in range(1, 111)]
    for issued, handle in _cluj_items(client=client):
        page = client.get(f"{CLUJ}/handle/123456789/{handle}").raise_for_status().text
        for path in sorted(set(re.findall(r"/bitstream/123456789/\d+/\d+/[\w.]+\.pdf", page))):
            jobs.append((f"{CLUJ}{path}", f"Gazeta {issued} (Cluj)"))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda job: _pdf_hits(client=client, url=job[0], label=job[1], tmp=Path(tmp)), jobs))
    read = [lines for lines in results if lines]
    print(f"step: R1 issues read {len(read)} of {len(jobs)} tried")
    for lines in read:
        print("\n".join(lines))


def _anno() -> None:
    for key, query in ANNO.items():
        print(f"step: {key} 1884")
        command = [sys.executable, "-m", "krakatoa_glows.anno_hit_search", query, "1884-01-01", "1884-04-30"]
        print(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


def main() -> None:
    """Run every census query once and print its hits."""
    with Client(timeout=90.0, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for url in UNREACHED:
            try:
                print(f"step: reach {url} {client.get(url, timeout=40.0).status_code}")
            except HTTPError as err:
                print(f"step: reach {url} failed {type(err).__name__}")
        for name, source in (("DIKDA", _kramerius), ("Gazeta", _gazeta)):
            try:
                source(client=client)
            except HTTPError as err:
                print(f"step: {name} failed {type(err).__name__}: {err}")
    _anno()


if __name__ == "__main__":
    main()
