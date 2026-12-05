"""Sum object sizes under an anonymous S3 prefix via paginated ListObjectsV2."""

import re
import sys
import urllib.parse
import urllib.request

p = sys.argv[1]
tok = None
n = 0
s = 0
while True:
    q = {"list-type": "2", "prefix": p, "max-keys": "1000"}
    if tok:
        q["continuation-token"] = tok
    t = (
        urllib.request.urlopen("https://nasa-irsa-wise.s3.us-west-2.amazonaws.com/?" + urllib.parse.urlencode(q))
        .read()
        .decode()
    )
    sz = [int(x) for x in re.findall(r"<Size>(\d+)</Size>", t)]
    n += len(sz)
    s += sum(sz)
    m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", t)
    if not m:
        break
    tok = m.group(1)
print(p, n, "objects", round(s / 1e12, 2), "TB")
