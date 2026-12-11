"""List ANNO full-text hits for a query and issue-date range, the snippets of one issue, or a hit's page crop.
ANNO's reading view sits behind a Cloudflare check, so hit pages are read from their IIIF crops instead.
Arguments: QUERY DATE_FROM DATE_TO [--title TITLE] | --snippets DOC_ID QUERY | --crops DOC_ID QUERY OUT_DIR
"""

import html
import pathlib
import re
import sys

from httpx import Client

REST = "https://anno.onb.ac.at/anno-suche/rest/search"
PAGE = 9
CROP = (1300, 1200)  # the column width and depth around a hit that holds its whole article
SAFE = re.compile(r"[^\w\s.,:;()\[\]/|'\"&+?=%#~-]", flags=re.UNICODE)


def _clean(text: str) -> str:
    return SAFE.sub(" ", html.unescape(re.sub(r"<[^>]+>", " ", text)))[:400]


def _hits(*, client: Client, query: str, date_from: str, date_to: str, title: str) -> None:
    params = {"text": query, "dateFrom": date_from, "dateTo": date_to, "from": 0}
    if title:
        params["title"] = title
    total, seen, printed = None, 0, set()
    while total is None or seen < total:
        params["from"] = seen
        body = client.get(f"{REST}/complex", params=params).raise_for_status().json()
        total = int(body["totalHits"])
        documents = body.get("documents", [])
        if not documents:
            break
        if seen == 0:
            print(f"hits {total} for {query}")
        for doc in documents:
            if doc["docId"] in printed:
                continue
            printed.add(doc["docId"])
            places = ", ".join(_clean(p) for p in doc.get("places", []))
            print(
                f"  {_clean(doc['docId'])} | {_clean(doc['displayTitle'])} | {places} | in-doc {int(doc['totalHitsInDoc'])}"
            )
        seen = int(body["lastHit"])
        if len(documents) < PAGE:
            break


def _snippets(*, client: Client, doc_id: str, query: str) -> None:
    body = client.get(f"{REST}/snippet", params={"documentId": doc_id, "query": query}).raise_for_status().json()
    for page in body.get("snippetPages", []):
        for snippet in page.get("snippets", []):
            print(f"  p{_clean(str(page['pageLabel']))} | {_clean(snippet['text'])}")
            print(f"    image {_clean(snippet['imageURL'])}")


def _crops(*, client: Client, doc_id: str, query: str, out_dir: str) -> None:
    body = client.get(f"{REST}/snippet", params={"documentId": doc_id, "query": query}).raise_for_status().json()
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for index, page in enumerate(body.get("snippetPages", [])):
        for snippet in page.get("snippets", []):
            url = snippet["imageURL"].partition("/0/default.jpg")[0]
            head, _, box = url.rpartition("/")[0].rpartition("/")
            left, top, _width, _height = (int(v) for v in box.split(","))
            wide = f"{max(left - 120, 0)},{max(top - 160, 0)},{CROP[0]},{CROP[1]}"
            target = out / f"{doc_id}_p{page['pageLabel']}_{index}.jpg"
            target.write_bytes(client.get(f"{head}/{wide}/{CROP[0]},/0/default.jpg").raise_for_status().content)
            print(f"  wrote {target}")


def main() -> None:
    """Run one ANNO hit list or one issue's snippets and print the result."""
    args = sys.argv[1:]
    with Client(timeout=90.0, follow_redirects=True) as client:
        if args[0] == "--crops":
            _crops(client=client, doc_id=args[1], query=args[2], out_dir=args[3])
            return
        if args[0] == "--snippets":
            _snippets(client=client, doc_id=args[1], query=args[2])
            return
        title = args[args.index("--title") + 1] if "--title" in args else ""
        _hits(client=client, query=args[0], date_from=args[1], date_to=args[2], title=title)


if __name__ == "__main__":
    main()
