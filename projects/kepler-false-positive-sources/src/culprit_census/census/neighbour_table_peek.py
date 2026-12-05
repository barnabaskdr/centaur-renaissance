"""Print the nearest-neighbour table's columns, first rows and count of distinct neighbour KOIs.
Arguments: NNS_FITS"""

import sys

import numpy as np
from astropy.table import Table

t = Table.read(sys.argv[1])
print(t.colnames, len(t))
print(t[:5])

print("unique nn_koi", len(np.unique(t["nn_koi"])))
