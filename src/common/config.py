"""Project paths and settings. Works both locally and in Google Colab.

In Colab, mount Drive first (notebooks/00_colab_setup.ipynb does this); the project is then at
/content/drive/MyDrive/S3orb-Soil-Minor. Locally, ROOT is the folder containing src/.
"""
from pathlib import Path
import os

COLAB_ROOT = Path("/content/drive/MyDrive/S3orb-Soil-Minor")

if COLAB_ROOT.exists():
    ROOT = COLAB_ROOT
else:
    ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
SWIG_RAW = DATA_RAW / "swig"
SMAP_RAW = DATA_RAW / "smap"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RESULTS_SWIG = RESULTS / "track1_swig"
RESULTS_SMAP = RESULTS / "track3_smap"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"

# Google Earth Engine Cloud project (registered non-commercial, Community tier)
EE_PROJECT = os.environ.get("EE_PROJECT", "s3orb-earthengine")

# Single seed used everywhere for reproducibility
SEED = 42

for p in [DATA_PROCESSED, RESULTS_SWIG, RESULTS_SMAP, FIGURES, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)
