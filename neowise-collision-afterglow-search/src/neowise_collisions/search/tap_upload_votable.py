"""Write the first N rows of a Gaia CSV as a minimal VOTable (source_id, ra, dec) for IRSA TAP upload."""

import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))[int(sys.argv[3]) : int(sys.argv[4])]
out = open(sys.argv[2], "w")
out.write(
    '<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>'
    '<FIELD name="sid" datatype="long"/><FIELD name="sra" datatype="double"/><FIELD name="sdec" datatype="double"/><DATA><TABLEDATA>'
)
for r in rows:
    out.write(f"<TR><TD>{int(r['source_id'])}</TD><TD>{float(r['ra'])}</TD><TD>{float(r['dec'])}</TD></TR>")
out.write("</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>")
