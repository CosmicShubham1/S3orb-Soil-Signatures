# S³orb — Every Soil Has an Absorption Signature

**From test tube to satellite: can the way a soil takes up water reveal what the soil is?**

S³orb (pronounced "sorb"; S³ = Shubham, Soumya, Shourya) is a V-semester minor project in the Department of Electronics and Communication Engineering, Dr. SPM IIIT Naya Raipur. We test one idea at three scales, using measured data only:

| Scale | Data | Question |
|---|---|---|
| **Point** | 5,023 field infiltration curves from the Soil Water Infiltration Global (SWIG) database | Does the *shape* of a cumulative-infiltration curve predict soil texture, sand, clay, organic carbon or bulk density? |
| **Satellite** | NASA SMAP L3 Enhanced 9 km soil moisture over India (2015–2026), CHIRPS rainfall, SoilGrids 2.0 texture | Does the drying timescale τ after rain add information on texture beyond climate? |
| **Tube** | Our own phone-camera videos of four soils wetting in a glass tube | Can a phone track the wetting front and separate fast and slow absorbers? |

Every model is small and trained by us (physics fits, LightGBM, a 1D CNN of about 24 thousand parameters). No large language model or generative model is used anywhere.

---

## Main findings (honest summary)

All numbers below come from the saved outputs in `results/`, produced by the scripts in `src/`.

- **Field curves (SWIG).** Texture is predicted only weakly from ring (1-D) curves: on held-out location blocks the best model reached macro-F1 **0.143**, against **0.035** for the majority baseline and **0.069** for the physics-fit features. Disc/tension (3-D) curves were not above chance. Regression of sand, clay, organic carbon and bulk density did not beat the training mean.
- **Curves identify their source, not their soil.** The same features predicted a curve's *location block* with balanced accuracy **0.738** (chance 0.20): between-source differences (instrument, protocol, site) dominate the curves.
- **H1 (shape differs by texture within a source):** not supported (within-block PERMANOVA, 1-D p = 0.126, 3-D p = 0.741).
- **Satellite (SMAP over India, 43,480 cells).** Adding τ to climate features raised R² for SoilGrids texture on held-out regions by **+0.043 (sand)** and **+0.118 (clay)**, with optimistic 95 % intervals above zero; the gain was about zero in cross-validation when drydowns were defined from CHIRPS rainfall. The effect is small and consistent with a minor role of texture in SMAP drying.
- **Tube pilot (4 soils, one tube each).** Wetting-front times to the bottom ranged from **4.6 s to 229.5 s**; packing and structure could outweigh texture in loosely filled tubes, so a fixed preparation protocol is needed. No accuracy is claimed from four tubes.
- All classifiers are **over-confident** (calibration checked from saved probabilities).

A paper on this work is in preparation, so the manuscript and the internal working logs (`reports/RESULTS.md`, `reports/DECISIONS.md`, mentioned in code comments) are not included here.

---

## Repository layout

```
S3orb-Soil-Signatures/
├── src/
│   ├── common/config.py        paths that work locally and in Google Colab
│   ├── track1_swig/            SWIG loading, cleaning, features, split, LightGBM, 1D CNN, H1 test, calibration, figures
│   ├── track3_smap/            Earth Engine export, drydown detection, τ fits, spatial split, CV, test, season analysis
│   └── pilot_videos/           tube-video manifest, frame extraction, wetting-front tracking, report
├── notebooks/                  Colab notebooks (setup; Track 1 model training)
├── app/                        S³orb Soil Advisor (Streamlit prototype: rule engine + retrieval-only Q&A)
├── data/
│   ├── raw/swig/               SWIG database files (CC BY 3.0, unedited)
│   ├── raw/smap/MANIFEST.csv   list of every Earth Engine export with SHA-256 (the exports are not in git)
│   ├── raw/videos/             pilot video manifest with SHA-256 (videos are not in git)
│   ├── raw/photos/             photos of the tube set-up
│   └── processed/              cleaned tables produced by the code
├── results/                    every result file (track1_swig/, track3_smap/, pilot_videos/)
├── figures/                    all figures (PNG + PDF)
├── requirements.txt            research pipeline packages
└── requirements-track3.txt     Track 3 (Earth Engine) environment
```

---

## Getting started

```bash
git clone https://github.com/CosmicShubham1/S3orb-Soil-Signatures.git
cd S3orb-Soil-Signatures
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

PyTorch (for the 1D CNN) is preinstalled in Google Colab; for local CPU use:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### Reproduce the results

| Part | Command | Notes |
|---|---|---|
| Track 1 (SWIG) | `python -m src.track1_swig.run_all` | rebuilds every data product from the raw SWIG files; models trained in `notebooks/03_swig_models.ipynb` (Colab) |
| Track 1 extras | `python -m src.track1_swig.h1_shape_texture`, `python -m src.track1_swig.calibration`, `python -m src.track1_swig.make_figures` | H1 PERMANOVA, calibration, figures |
| Track 3 (SMAP) | `python -m src.track3_smap.run_all --stage {smoke,export,cv,test}` | needs an Earth Engine account and project; `export` re-downloads about 2 GB and checks it against `data/raw/smap/MANIFEST.csv` |
| Tube pilot | `python -m src.pilot_videos.manifest` → `extract` → `analyse` → `report` | needs the original videos (not in git) |

The test sets were used once; seeds are fixed (42 / 33). Re-running will reproduce the saved outputs, but please do not re-tune on the test blocks.

### Run the Soil Advisor app

```bash
pip install -r app/requirements-app.txt
streamlit run app/app.py
```

The retrieval Q&A tab needs the sentence-embedding model weights, which are too large for git. Download `model.safetensors` of [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) into `app/models/minilm/`. The advisor is a research prototype: every rule is traced to a source or marked "to verify", it gives no fertiliser doses, and it has not been validated with farmers.

---

## Data sources and licences

| Data | Source | Licence |
|---|---|---|
| SWIG | Rahmati et al. (2018), *Earth Syst. Sci. Data* 10:1237–1263; doi:10.1594/PANGAEA.885492 | CC BY 3.0 |
| SMAP L3 Enhanced 9 km | NASA / NSIDC, Earth Engine `NASA/SMAP/SPL3SMP_E/006` | see source |
| SoilGrids 2.0 | Poggio et al. (2021); Earth Engine `projects/soilgrids-isric/{sand,clay}_mean` | CC BY 4.0 |
| CHIRPS daily | Funk et al. (2015); Earth Engine `UCSB-CHG/CHIRPS/DAILY` | see source |
| Global Aridity Index v3 | Zomer et al. (2022); `projects/sat-io/open-datasets/global_ai/global_ai_yearly` | see source |
| Tube videos | our own recordings, 13 Dec 2026 | — |

Not included in this repository: raw Earth Engine exports (about 2 GB; re-create with the export stage), the four tube videos (about 1 GB each; SHA-256 in the manifest), the MiniLM weights, and intermediate checkpoints that the pipeline re-creates.

---

## Team

- **Shubham Kumar**
- **Shourya Vaidhya Jain**
- **Soumya Awasthi**

Supervisor: **Dr. Abhishek Sharma**, Department of ECE, Dr. SPM IIIT Naya Raipur.

## Acknowledgment

We thank the authors of the SWIG database and the SMAP, SoilGrids, CHIRPS and Global Aridity Index teams for making their data openly available.
