"""Measured features: simple numbers computed from the thumbnail's pixels (numpy only, no model).

colourfulness : Hasler & Suesstrunk (2003): spread + mean of the two opponent colour channels
                rg = R - G and yb = (R + G) / 2 - B  (0 = gray image; higher = more colourful)
brightness    : mean brightness (luma 0.299 R + 0.587 G + 0.114 B, scaled 0-1)
contrast      : standard deviation of the brightness (RMS contrast, 0-1)
clutter       : share of edge pixels: Sobel gradient of the brightness > EDGE (a step of about 1/8
                of the full brightness range between neighbouring pixels counts as an edge)

Each feature is turned into a yes/no element WITHIN its channel, because channels differ in their
house style: yes = above the channel's median; p_ = rank within the channel (0 = lowest, 1 = highest).
Uses all thumbnails of a channel and never the top/bottom labels.
Writes (docs/INTERFACES.md): data/processed/measured.csv (video_id + the raw value of each feature)
"""
import numpy as np
import pandas as pd
from PIL import Image

from .config import abs_path

EDGE = 0.5   # Sobel magnitude on 0-1 brightness: 0.5 ≈ a step of 0.125 between neighbours (fixed before any result)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0


def _sobel(y: np.ndarray) -> np.ndarray:
    """Gradient magnitude with 3x3 Sobel kernels (inner pixels only)."""
    gx = (y[:-2, 2:] + 2 * y[1:-1, 2:] + y[2:, 2:]) - (y[:-2, :-2] + 2 * y[1:-1, :-2] + y[2:, :-2])
    gy = (y[2:, :-2] + 2 * y[2:, 1:-1] + y[2:, 2:]) - (y[:-2, :-2] + 2 * y[:-2, 1:-1] + y[:-2, 2:])
    return np.hypot(gx, gy)


def features(img: Image.Image) -> dict:
    """Raw values of all measured features for one image."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float64)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    colourfulness = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    y = _luma(rgb)
    return dict(colourfulness=float(colourfulness), brightness=float(y.mean()), contrast=float(y.std()),
                clutter=float((_sobel(y) > EDGE).mean()))


def measure(cfg, df: pd.DataFrame) -> pd.DataFrame:
    """Raw values for every thumbnail of df (video_id, thumb_path) → measured.csv, same row order as df."""
    rows = [features(Image.open(abs_path(cfg, p))) for p in df.thumb_path]
    raw = pd.DataFrame(rows)[list(cfg["measured"])]
    out = pd.concat([df[["video_id"]].reset_index(drop=True), raw.round(5)], axis=1)
    out.to_csv(cfg["processed"] / "measured.csv", index=False)
    return raw


def within_channel(raw: pd.DataFrame, channels) -> tuple[pd.DataFrame, pd.DataFrame]:
    """→ (p = rank within the channel 0-1, has = above the channel's median). Rows in the order of raw."""
    ch = pd.Series(np.asarray(channels), index=raw.index)
    p = raw.groupby(ch).rank(pct=True, method="average")
    p = (p - p.groupby(ch).transform("min")) / (p.groupby(ch).transform("max") - p.groupby(ch).transform("min"))
    has = raw > raw.groupby(ch).transform("median")
    return p.fillna(0.5), has
