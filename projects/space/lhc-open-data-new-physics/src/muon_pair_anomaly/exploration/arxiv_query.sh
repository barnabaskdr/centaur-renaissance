#!/bin/bash
# usage: src/muon_pair_anomaly/exploration/arxiv_query.sh <encoded query> <max> <tag>
out="$(cd "$(dirname "$0")/.." && pwd)/data/arx_$3.xml"
curl -sL "https://export.arxiv.org/api/query?search_query=$1&max_results=$2&sortBy=submittedDate&sortOrder=descending" -o "$out"
python3 -I -c "
import sys,xml.etree.ElementTree as E
ns={'a':'http://www.w3.org/2005/Atom','o':'http://a9.com/-/spec/opensearch/1.1/'}
r=E.parse(sys.argv[1]).getroot();print('TOTAL',r.find('o:totalResults',ns).text)
for e in r.findall('a:entry',ns):
  print(e.find('a:id',ns).text.split('/abs/')[-1],e.find('a:published',ns).text[:10],' '.join(e.find('a:title',ns).text.split())[:120])
" "$out"
sleep 3
