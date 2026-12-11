"""Query the arXiv API and print id, date, title, first authors and abstract head for each hit."""

import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}


def text(e: ET.Element, path: str) -> str:
    """Return a child element's text, failing on a feed without it."""
    node = e.find(path, NS)
    if node is None or node.text is None:
        raise ValueError(f"arXiv feed: no {path}")
    return node.text


def run(q=None, ids=None, n=50, full=False):
    """Print the newest arXiv entries matching a query or an id list."""
    p = {"max_results": n, "sortBy": "submittedDate", "sortOrder": "descending"}
    if q:
        p["search_query"] = q
    if ids:
        p["id_list"] = ids
        p.pop("sortBy")
        p.pop("sortOrder")
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(p)
    for k in range(6):
        try:
            x = ET.fromstring(urllib.request.urlopen(url, timeout=120).read())
            break
        except Exception as ex:
            print("retry", k, ex, file=sys.stderr)
            time.sleep(20 * (k + 1))
    else:
        raise SystemExit(f"arXiv unreachable: {url}")
    tot = text(x, "o:totalResults")
    print(f"### {q or ids} total={tot}")
    for e in x.findall("a:entry", NS):
        i = text(e, "a:id").rsplit("/", 1)[-1]
        t = " ".join(text(e, "a:title").split())
        au = [text(a, "a:name") for a in e.findall("a:author", NS)]
        s = " ".join(text(e, "a:summary").split())
        print(f"- {i} {text(e, 'a:published')[:10]} | {t} | {', '.join(au[:4])}{' et al.' if len(au) > 4 else ''}")
        print("    " + (s if full else s[:300]))
    time.sleep(3.5)


if __name__ == "__main__":
    full = "--full" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--full"]
    if args[0] == "ids":
        run(ids=args[1], full=True)
    else:
        for q in args:
            run(q=q, full=full)
