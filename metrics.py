from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from stokes_utils import as_gray


def psnr(img: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    a, b = np.asarray(img, np.float32), np.asarray(ref, np.float32)
    if a.shape != b.shape:
        raise ValueError(f"psnr shape mismatch: {a.shape} vs {b.shape}")
    return float(peak_signal_noise_ratio(b, a, data_range=data_range))


def ssim(img: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    a, b = np.asarray(img, np.float32), np.asarray(ref, np.float32)
    if a.shape != b.shape:
        raise ValueError(f"ssim shape mismatch: {a.shape} vs {b.shape}")
    if min(a.shape[:2]) < 3:
        return float("nan")
    win = 7 if min(a.shape[:2]) >= 7 else 3
    return float(structural_similarity(
        b, a, data_range=data_range, win_size=win,
        channel_axis=-1 if a.ndim == 3 else None,
    ))


def eme(img: np.ndarray, block: int = 8, eps: float = 1e-6) -> float:
    g = as_gray(img)
    bh, bw = g.shape[0] // block, g.shape[1] // block
    if bh < 2 or bw < 2:
        return 0.0
    v = g[: bh * block, : bw * block].reshape(bh, block, bw, block)
    return float(np.mean(20.0 * np.log((v.max(axis=(1, 3)) + eps) / (v.min(axis=(1, 3)) + eps))))


def entropy(img: np.ndarray, bins: int = 256) -> float:
    hist, _ = np.histogram(as_gray(img), bins=bins, range=(0.0, 1.0))
    p = hist.astype(np.float64)
    p /= p.sum() + 1e-12
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def michelson_contrast(img: np.ndarray, percentiles: tuple = (1.0, 99.0)) -> float:
    lo, hi = np.percentile(as_gray(img), percentiles)
    return float((hi - lo) / (hi + lo)) if hi + lo > 1e-8 else 0.0


def local_michelson(img: np.ndarray, block: int = 32) -> float:
    g = as_gray(img)
    bh, bw = g.shape[0] // block, g.shape[1] // block
    if bh < 1 or bw < 1:
        return michelson_contrast(img)
    v = g[: bh * block, : bw * block].reshape(bh, block, bw, block)
    mx, mn = v.max(axis=(1, 3)), v.min(axis=(1, 3))
    return float(np.mean((mx - mn) / (mx + mn + 1e-8)))


def evaluate(degraded: np.ndarray, restored: np.ndarray,
             gt: Optional[np.ndarray] = None, block: int = 8) -> Dict[str, Dict[str, float]]:
    def pack(x: np.ndarray) -> Dict[str, float]:
        d = {
            "EME": eme(x, block),
            "Entropy": entropy(x),
            "Michelson": michelson_contrast(x),
            "LocalMichelson": local_michelson(x),
        }
        if gt is not None:
            d["PSNR"] = psnr(x, gt)
            d["SSIM"] = ssim(x, gt)
        return d

    before, after = pack(degraded), pack(restored)
    gain = {}
    for k, a in after.items():
        b = before[k]
        gain[k] = (a - b) if k in ("PSNR", "SSIM") else (a / b if b > 1e-9 else float("inf"))
    return {"before": before, "after": after, "gain": gain}
