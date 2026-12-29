"""Small 1D CNN on feature set b (shape) and c (shape + fit features). Settings fixed in
reports/DECISIONS.md (12 Dec 2026); nothing is tuned, no early stopping.

Run from the project root (intended for Google Colab; CPU is enough and is used for reproducibility):
    python -m src.track1_swig.train_cnn            # 5-fold CV -> out-of-fold predictions
    python -m src.track1_swig.train_cnn --final    # ONE run: train on all training data, predict test
    python -m src.track1_swig.train_cnn --dry-run  # build the networks, print parameter counts, train nothing

Network (input = 32-point shape curve, 1 channel):
    Conv1d(1->32, k=7) + BatchNorm + ReLU
    Conv1d(32->64, k=5) + BatchNorm + ReLU
    Conv1d(64->64, k=3) + BatchNorm + ReLU
    global average pooling -> [64 values] (+ standardised fit features for set c) -> Linear -> output
Training: Adam lr 1e-3, batch 64, 100 epochs, class-weighted cross-entropy (classification) or MSE
on the standardised target (regression), seed 42, CPU.

Outputs (results/track1_swig/): predictions_cnn_cv.parquet / predictions_cnn_test.parquet,
model_info_cnn_cv.csv / model_info_cnn_test.csv (parameter count, seconds, hardware).
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch  # imported before numpy/pandas: on some Windows installs torch's DLLs fail to load otherwise
from torch import nn
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.config import RESULTS_SWIG, SEED  # noqa: E402
from src.track1_swig.modeling_common import (FIT_COEF_COLS, FIT_COLS, GROUPS, SHAPE_COLS, TARGETS,  # noqa: E402
                                             hardware, load_group, prediction_records, splits_for, task_frame)

EPOCHS, BATCH, LR = 100, 64, 1e-3
DEVICE = torch.device("cpu")


class SmallCNN(nn.Module):
    def __init__(self, n_out: int, n_extra: int = 0):
        super().__init__()
        def block(cin, cout, k):
            return [nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU()]
        self.body = nn.Sequential(*block(1, 32, 7), *block(32, 64, 5), *block(64, 64, 3), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Linear(64 + n_extra, n_out)

    def forward(self, x, extra=None):
        h = self.body(x).squeeze(-1)                     # (batch, 64)
        if extra is not None:
            h = torch.cat([h, extra], dim=1)
        return self.head(h)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def extra_features(tdf, group, tr_idx):
    """Set c: log1p of the non-negative fit coefficients, R2 as is; standardised on the training rows."""
    E = tdf[FIT_COLS[group]].copy()
    for c in FIT_COEF_COLS[group]:
        E[c] = np.log1p(E[c])
    E = E.to_numpy(float)
    mu, sd = E[tr_idx].mean(0), E[tr_idx].std(0)
    sd[sd == 0] = 1.0
    return (E - mu) / sd


def train_and_predict(X, E, y, tr, ev, task, classes):
    """Train one network on rows tr, predict rows ev. Returns (y_pred, proba or None, model)."""
    set_seed(SEED)
    n_out = len(classes) if task == "class" else 1
    model = SmallCNN(n_out, 0 if E is None else E.shape[1]).to(DEVICE)
    xt = torch.tensor(X[:, None, :], dtype=torch.float32)
    et = None if E is None else torch.tensor(E, dtype=torch.float32)
    if task == "class":
        yi = np.array([classes.index(v) for v in y])
        counts = np.bincount(yi[tr], minlength=len(classes)).astype(float)
        present = counts > 0                              # 'balanced' weights; absent classes get 0
        w = np.zeros(len(classes)); w[present] = len(tr) / (present.sum() * counts[present])
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
        yt = torch.tensor(yi, dtype=torch.long)
    else:
        mu, sd = y[tr].astype(float).mean(), y[tr].astype(float).std() or 1.0
        loss_fn = nn.MSELoss()
        yt = torch.tensor((y.astype(float) - mu) / sd, dtype=torch.float32)[:, None]
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(SEED)
    tr_t = torch.tensor(tr)
    model.train()
    for _ in range(EPOCHS):
        for b in tr_t[torch.randperm(len(tr_t), generator=gen)].split(BATCH):
            if len(b) < 2:          # BatchNorm needs >= 2 samples; a 1-sample last batch is skipped
                continue
            opt.zero_grad()
            out = model(xt[b], None if et is None else et[b])
            loss_fn(out, yt[b]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        out = model(xt[ev], None if et is None else et[ev])
    if task == "class":
        proba = torch.softmax(out, 1).numpy()
        return np.array(classes)[proba.argmax(1)], proba, model
    return out.numpy()[:, 0] * sd + mu, None, model


def main(final: bool = False, dry_run: bool = False) -> None:
    torch.set_num_threads(1)        # deterministic CPU results
    phase = "test" if final else "cv"
    preds, info = [], []
    for group in GROUPS:
        df = load_group(group)
        for target, task in TARGETS.items():
            tdf = task_frame(df, target)
            classes = sorted(tdf[target].unique()) if task == "class" else None
            X = tdf[SHAPE_COLS].to_numpy(float)
            y = tdf[target].to_numpy()
            for fs in "bc":
                n_extra = 0 if fs == "b" else len(FIT_COLS[group])
                if dry_run:
                    m = SmallCNN(len(classes) if task == "class" else 1, n_extra)
                    print(f"{group} {target:13s} fs={fs}: n={len(tdf):4d}  outputs={len(classes) if classes else 1:2d}  "
                          f"parameters={n_params(m):,}")
                    continue
                for sp in splits_for(tdf, final):
                    E = None if fs == "b" else extra_features(tdf, group, sp.train_idx)
                    t0 = time.time()
                    y_pred, proba, model = train_and_predict(X, E, y, sp.train_idx, sp.eval_idx, task, classes)
                    secs = time.time() - t0
                    preds += prediction_records(tdf, sp.eval_idx, target, task, group, "cnn", fs, sp.fold,
                                                y_pred, proba, classes)
                    info.append({"group": group, "target": target, "model": "cnn", "featureset": fs,
                                 "fold": sp.fold, "n_train": len(sp.train_idx), "n_eval": len(sp.eval_idx),
                                 "n_parameters": n_params(model), "epochs": EPOCHS,
                                 "train_seconds": round(secs, 2), "device": str(DEVICE), "hardware": hardware(),
                                 "torch": torch.__version__})
                    print(f"{group} {target} fs={fs} fold {sp.fold}: {secs:.1f} s")
    if dry_run:
        return
    pd.DataFrame(preds).to_parquet(RESULTS_SWIG / f"predictions_cnn_{phase}.parquet", index=False)
    pd.DataFrame(info).to_csv(RESULTS_SWIG / f"model_info_cnn_{phase}.csv", index=False)
    print(f"Saved {len(preds)} predictions -> {RESULTS_SWIG / f'predictions_cnn_{phase}.parquet'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="train on all training data and predict the TEST set (run once)")
    ap.add_argument("--dry-run", action="store_true", help="print parameter counts only, train nothing")
    a = ap.parse_args()
    main(final=a.final, dry_run=a.dry_run)
