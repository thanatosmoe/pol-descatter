from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

EPS = 1e-8
LUM = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(str(path))
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"decode failed: {path}")
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return img


def imwrite_unicode(path: str | Path, img: np.ndarray, jpg_quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    arr = img
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, arr, params)
    if not ok:
        raise IOError(f"encode failed: {path}")
    buf.tofile(str(path))


def to_float_image(img: np.ndarray, name: str = "image") -> np.ndarray:
    if img is None:
        raise ValueError(f"{name} is None")
    arr = np.asarray(img)
    if arr.ndim not in (2, 3):
        raise ValueError(f"{name}: unexpected shape {arr.shape}")

    if arr.dtype == np.bool_:
        arr = arr.astype(np.float32)
    elif np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float32)
        mx = float(arr.max()) if arr.size else 0.0
        if mx > 2.0:
            arr = arr / (255.0 if mx <= 255.0 + 1e-3 else mx)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def as_gray(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[..., 0]
        if arr.shape[2] >= 3:
            return arr[..., :3] @ LUM
    raise ValueError(f"cannot convert to gray: {arr.shape}")


def to_3ch(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        return np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=-1)
    return arr[..., :3]


@dataclass
class StokesImage:
    s0: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    angles: Tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
    mode: str = "dofp"

    def __post_init__(self) -> None:
        for k in ("s0", "s1", "s2"):
            setattr(self, k, np.asarray(getattr(self, k), dtype=np.float32))
        if not (self.s0.shape == self.s1.shape == self.s2.shape):
            raise ValueError("S0/S1/S2 shape mismatch")

    @cached_property
    def polarized_intensity(self) -> np.ndarray:
        return np.hypot(self.s1, self.s2)

    @cached_property
    def dolp(self) -> np.ndarray:
        return np.clip(self.polarized_intensity / (self.s0 + EPS), 0.0, 1.0)

    @cached_property
    def aop(self) -> np.ndarray:
        return 0.5 * np.arctan2(self.s2, self.s1)

    @property
    def aop_deg(self) -> np.ndarray:
        return np.degrees(self.aop)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.s0.shape

    def luminance(self) -> "StokesImage":
        if self.s0.ndim == 2:
            return self
        return StokesImage(as_gray(self.s0), as_gray(self.s1), as_gray(self.s2),
                           self.angles, self.mode)


def stokes_from_angles(i0: np.ndarray, i45: np.ndarray, i90: np.ndarray,
                       i135: np.ndarray) -> StokesImage:
    i0, i45, i90, i135 = (to_float_image(v, n) for v, n in
                          ((i0, "I0"), (i45, "I45"), (i90, "I90"), (i135, "I135")))
    if not (i0.shape == i45.shape == i90.shape == i135.shape):
        raise ValueError(f"frame size mismatch: {i0.shape} {i45.shape} {i90.shape} {i135.shape}")
    return StokesImage(
        s0=0.5 * (i0 + i45 + i90 + i135),
        s1=i0 - i90,
        s2=i45 - i135,
        angles=(0.0, 45.0, 90.0, 135.0),
        mode="dofp",
    )


def stokes_from_pair(i_max: np.ndarray, i_min: np.ndarray,
                     axis_deg: float = 0.0) -> StokesImage:
    i_max = to_float_image(i_max, "I_max")
    i_min = to_float_image(i_min, "I_min")
    if i_max.shape != i_min.shape:
        raise ValueError("pair size mismatch")
    p = np.maximum(i_max - i_min, 0.0)
    th2 = np.deg2rad(2.0 * axis_deg)
    return StokesImage(
        s0=i_max + i_min,
        s1=p * np.cos(th2),
        s2=p * np.sin(th2),
        angles=(axis_deg, axis_deg + 90.0),
        mode="pair",
    )


def normalize_for_display(x: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    a, b = np.percentile(arr, [lo, hi])
    if b - a < 1e-6:
        return np.zeros_like(arr)
    return np.clip((arr - a) / (b - a), 0.0, 1.0)


def aop_to_rgb(aop: np.ndarray, dolp: np.ndarray, s0: np.ndarray,
               dolp_threshold: float = 0.05, sat_gain: float = 1.0) -> np.ndarray:
    aop = as_gray(np.asarray(aop, np.float32))
    dolp = as_gray(np.asarray(dolp, np.float32))
    s0 = as_gray(np.asarray(s0, np.float32))

    hue = ((aop + np.pi / 2.0) % np.pi) / np.pi * 360.0
    sat = np.clip(dolp / max(dolp_threshold, 1e-6) * sat_gain, 0.0, 1.0)
    val = normalize_for_display(s0, 0.5, 99.5)
    hsv = np.stack([hue, sat * 255.0, val * 255.0], axis=-1).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    gray = np.repeat(normalize_for_display(s0, 0.5, 99.5)[..., None], 3, axis=-1)
    return np.where((dolp < dolp_threshold)[..., None], gray, rgb)


def dolp_mask(dolp: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    return np.asarray(dolp) >= threshold


def setup_matplotlib(cjk: bool = True) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import rcParams, font_manager

    rcParams["axes.unicode_minus"] = False
    rcParams["figure.facecolor"] = "white"
    rcParams["savefig.facecolor"] = "white"
    if not cjk:
        return False

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                 "WenQuanYi Micro Hei", "PingFang SC", "Arial Unicode MS"):
        if name in available:
            rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            rcParams["font.family"] = "sans-serif"
            return True
    return False
