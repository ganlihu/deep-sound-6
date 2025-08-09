"""
Windowing & labelling pipeline aligned with the “Deep Sound” paper.

Outputs
-------
X : dict[dataset][segment] → list[np.ndarray]   # (window_len, 1)
y : dict[dataset][segment] → list[str]          # event labels
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd

# ─── 相对导入，不要改回绝对 ──────────────────────────────────────────
from .cache_manager import DatasetCache
from . import utils_data_sources as utils

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# constants
CLASSES = ["bite", "chew", "chew-bite", "other"]
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}

_RAW2STD = {
    # bite
    "b": "bite", "bite": "bite",
    # chew
    "c": "chew", "chew": "chew",
    "r": "chew", "rumination-chew": "chew",
    "g": "chew", "grazing-chew": "chew",
    # chew-bite
    "x": "chew-bite", "chewbite": "chew-bite", "chew-bite": "chew-bite",
    "cb": "chew-bite", "c-b": "chew-bite",
    # other / noise
    "u": "other", "unk": "other", "unknown": "other",
    "n": "other", "noise": "other", "sil": "other", "silence": "other",
    "bg": "other", "background": "other", "no-event": "other",
}

# ----------------------------------------------------------------------
# helpers
def map_raw_event(raw_event: str) -> str:
    return _RAW2STD.get(raw_event.strip().lower(), "other")


def get_windows(audio: np.ndarray, sr: int, width_s: float, overlap: float) -> list[np.ndarray]:
    win = int(sr * width_s)
    hop = int(win * (1 - overlap))
    return [audio[i : i + win] for i in range(0, len(audio) - win + 1, hop)]


def assign_window_labels(
    df: pd.DataFrame, starts: np.ndarray, ends: np.ndarray, thresh: float
) -> list[str]:
    labels = []
    for s, e in zip(starts, ends):
        ov = df.apply(lambda r: max(0, min(e, r.end) - max(s, r.start)), axis=1)
        ok = ov / (e - s) >= thresh
        labels.append(df.loc[ok, "jm_event"].iloc[0] if ok.any() else "other")
    return labels


# ----------------------------------------------------------------------
def main(
    data_source_names: list[str] | None = None,
    audio_sampling_frequency: int = 16_000,
    window_width: float = 0.30,
    window_overlap: float = 0.50,
    label_overlapping_threshold: float = 0.40,
    filter_noises: bool = True,
    invalidate_cache: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:

    if data_source_names is None:
        data_source_names = ["jm2020"]

    cache = DatasetCache()
    cached = cache.load(
        data_source_names=data_source_names,
        audio_sampling_frequency=audio_sampling_frequency,
        window_width=window_width,
        window_overlap=window_overlap,
        label_overlapping_threshold=label_overlapping_threshold,
        filter_noises=filter_noises,
    )
    if cached and not invalidate_cache:
        logger.info("Loaded dataset from cache.")
        return cached

    logger.info("Building dataset from scratch …")
    info = utils.list_datasets()
    for ds in data_source_names:
        if ds not in info:
            raise ValueError(f"Dataset '{ds}' not found in data/raw")

    X, Y = {}, {}
    for ds in data_source_names:
        files = utils.get_files_in_dataset(info[ds])
        logger.info(f"[{ds}] found {len(files)} audio files.")
        X_seg, Y_seg = {}, {}

        for wav_path, lbl_path in files:
            seg = Path(wav_path).stem
            signal, sr0 = librosa.load(wav_path, sr=None, mono=True)
            if sr0 != audio_sampling_frequency:
                signal = librosa.resample(y=signal, orig_sr=sr0, target_sr=audio_sampling_frequency)
            if filter_noises:
                pass  # optional denoise

            df = pd.read_csv(lbl_path, sep=r"[\t, ]+", engine="python", names=["start", "end", "jm_event"])
            df["jm_event"] = df["jm_event"].apply(map_raw_event)

            win = get_windows(signal, audio_sampling_frequency, window_width, window_overlap)
            step_s = window_width * (1 - window_overlap)
            starts = np.arange(len(win)) * step_s
            ends = starts + window_width
            labels = assign_window_labels(df, starts, ends, label_overlapping_threshold)

            X_seg[seg] = [w.reshape(-1, 1) for w in win]
            Y_seg[seg] = labels

        X[ds], Y[ds] = X_seg, Y_seg

    cache.save(
        X,
        Y,
        data_source_names=data_source_names,
        audio_sampling_frequency=audio_sampling_frequency,
        window_width=window_width,
        window_overlap=window_overlap,
        label_overlapping_threshold=label_overlapping_threshold,
        filter_noises=filter_noises,
    )
    logger.info("Dataset cached and ready.")
    return X, Y

# ----------------------------------------------------------------------
# CLI 入口：允许 “python -m src.data.make_dataset” 直接运行
if __name__ == "__main__":
    import argparse, logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    p = argparse.ArgumentParser(description="Build / load windowed datasets")
    p.add_argument("--datasets", nargs="+", default=["jm2020"],
                   help="数据集名称（位于 data/raw/ 下）")
    p.add_argument("--sr", type=int, default=16000, help="目标采样率")
    p.add_argument("--win-sec", type=float, default=0.30, help="窗口宽度 (s)")
    p.add_argument("--overlap", type=float, default=0.50, help="窗口重叠率 0-1")
    p.add_argument("--overlap-th", type=float, default=0.40, help="标签重叠阈值")
    p.add_argument("--no-filter-noise", action="store_true", help="不做降噪")
    p.add_argument("--invalidate-cache", action="store_true", help="忽略已有缓存重新构建")

    args = p.parse_args()
    main(
        data_source_names=args.datasets,
        audio_sampling_frequency=args.sr,
        window_width=args.win_sec,
        window_overlap=args.overlap,
        label_overlapping_threshold=args.overlap_th,
        filter_noises=not args.no_filter_noise,
        invalidate_cache=args.invalidate_cache,
    )