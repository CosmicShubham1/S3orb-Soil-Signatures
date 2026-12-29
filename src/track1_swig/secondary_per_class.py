"""Secondary analysis S3 (DECISIONS.md, 12 Dec 2026) — which 1-D texture classes do the curves
separate under the main CV?  No training: reads the existing out-of-fold predictions.

Run from the project root:
    python -m src.track1_swig.secondary_per_class

Outputs
  results/track1_swig/secondary/s3_per_class_1D.csv : per model x class precision, recall, F1,
      support, number of training blocks with that class, flag (support < 10 or blocks < 3)
  figures/s3_cm_cv_1D_<model>_<featureset>.png      : confusion matrices (counts) of the six 1-D models
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import FIGURES, RESULTS_SWIG  # noqa: E402

OUT = RESULTS_SWIG / "secondary"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    preds = pd.concat([pd.read_parquet(RESULTS_SWIG / f"predictions_{m}_cv.parquet") for m in ("lgbm", "cnn")])
    d = preds[(preds["group"] == "1-D") & (preds["target"] == "texture_label")]
    blocks = d.drop_duplicates("curve_id").groupby("y_true_cls")["loc_block"].nunique()
    rows = []
    for (model, fs), g in d.groupby(["model", "featureset"]):
        yt, yp = g["y_true_cls"].to_numpy(), g["y_pred_cls"].to_numpy()
        for c in sorted(np.unique(yt)):
            tp = int(np.sum((yt == c) & (yp == c))); fp = int(np.sum((yt != c) & (yp == c)))
            fn = int(np.sum((yt == c) & (yp != c)))
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn)
            f1 = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
            sup, nb = int(np.sum(yt == c)), int(blocks[c])
            rows.append({"model": model, "featureset": fs, "class": c, "support": sup, "n_blocks": nb,
                         "precision": prec, "recall": rec, "f1": f1, "n_predicted": int(np.sum(yp == c)),
                         "flag_small": sup < 10 or nb < 3})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "s3_per_class_1D.csv", index=False)

    # Confusion-matrix figures from the CSVs written by evaluate.py (same numbers, no recomputation)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for (model, fs) in out[["model", "featureset"]].drop_duplicates().itertuples(index=False):
        cm = pd.read_csv(RESULTS_SWIG / "confusion" / f"cm_cv_1D_texture_label_{model}_{fs}.csv", index_col=0)
        labels = [c.replace("pred: ", "") for c in cm.columns]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cm.to_numpy(), cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, int(cm.iat[i, j]), ha="center", va="center", fontsize=6)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"1-D texture, CV out-of-fold, {model} ({fs}) — secondary S3", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"s3_cm_cv_1D_{model}_{fs}.png", dpi=200)
        plt.close(fig)
    piv = out.pivot_table(index=["class", "support", "n_blocks"], columns=["model", "featureset"], values="f1")
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(piv.to_string())
    print(f"Saved {OUT / 's3_per_class_1D.csv'} and 6 figures in {FIGURES}")


if __name__ == "__main__":
    main()
