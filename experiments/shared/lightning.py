"""Lightning trainer factory dùng chung cho experiments."""
from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl


def make_trainer(max_epochs: int, out_dir: str | Path, monitor: str = "val_loss"):
    """Trainer với checkpoint + early-stop theo `monitor`."""
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return pl.Trainer(
        max_epochs=max_epochs,
        default_root_dir=str(out_dir),
        callbacks=[
            ModelCheckpoint(dirpath=str(out_dir), monitor=monitor, save_last=True),
            EarlyStopping(monitor=monitor, patience=3),
        ],
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
    )
