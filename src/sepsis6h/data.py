"""Ham .psv dosyalarini tek bir saatlik tabloya (parquet) donusturur."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import HOSPITALS, path


def build_hourly(cfg: dict, force: bool = False) -> pd.DataFrame:
    out = path(cfg, "interim") / "hourly.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    raw = path(cfg, "raw")
    frames = []
    for h in HOSPITALS:
        files = sorted((raw / f"training_set{h}").glob("p*.psv"))
        if not files:
            raise FileNotFoundError(f"{raw}/training_set{h} bos: once scripts/download_data.sh calistirin")
        for f in tqdm(files, desc=f"Hastane {h}", mininterval=5):
            df = pd.read_csv(f, sep="|")
            df.insert(0, "patient_id", f.stem)
            df.insert(1, "hospital", h)
            frames.append(df)
    hourly = pd.concat(frames, ignore_index=True)
    num = hourly.columns.difference(["patient_id", "hospital", "ICULOS", "SepsisLabel"])
    hourly[num] = hourly[num].astype(np.float32)
    hourly["ICULOS"] = hourly["ICULOS"].astype(np.int32)
    hourly["SepsisLabel"] = hourly["SepsisLabel"].astype(np.int8)
    hourly["hospital"] = hourly["hospital"].astype("category")
    out.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(out, index=False)
    return hourly
