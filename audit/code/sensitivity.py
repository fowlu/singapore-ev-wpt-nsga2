import subprocess, sys, pandas as pd
from pathlib import Path
from config import RESULTS
# Lightweight scenario driver. It changes DMAX / peak fraction by temporary config edits,
# runs 3 seeds, then restores the file. Use only after the main run works.
print('This script is a template for final sensitivity experiments. Main run first.')
