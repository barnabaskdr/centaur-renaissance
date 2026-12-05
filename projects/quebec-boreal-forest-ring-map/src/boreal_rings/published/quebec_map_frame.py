"""Locate Figure 4's map frame (thick border) in the 200-dpi render."""

import sys

import numpy as np
from PIL import Image

a = np.asarray(Image.open(sys.argv[1]).convert("L")) < 100
cols = a.mean(axis=0)
rows = a.mean(axis=1)
print("cols>0.35", [i for i, v in enumerate(cols) if v > 0.35][:20], [i for i, v in enumerate(cols) if v > 0.35][-20:])
print("rows>0.25", [i for i, v in enumerate(rows) if v > 0.25][:20], [i for i, v in enumerate(rows) if v > 0.25][-20:])
