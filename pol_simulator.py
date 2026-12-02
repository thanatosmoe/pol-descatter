from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from stokes_utils import imread_unicode, to_float_image

ArrayLike = Union[float, Sequence[float], np.ndarray]


@dataclass
class SimulationResult:
    frames: Dict[float, np.ndarray]
    frames_u8: Dict[float, np.ndarray]
    gt: np.ndarray
    t_map: np.ndarray
    airlight: np.ndarray
    a_inf: np.ndarray
    p_a: float
    theta_a_deg: float
    angles: Tuple[float, ...]
    noisy: bool = False
    theta_a_map: Optional[np.ndarray] = None

    def frame_bundle(self, use_u8: bool = False) -> Dict[float, np.ndarray]:
        return self.frames_u8 if use_u8 else self.frames


def make_transmission_map(shape: Tuple[int, int], t_near: float = 0.72,
                          t_far: float = 0.06, horizon: float = 0.33,
                          ripple: float = 0.03,
                          seed: int = 0) -> np.ndarray:
    h, w = shape
    rng = np.random.default_rng(seed)

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    depth = np.clip((horizon - yy) / max(horizon, 1e-6), 0.0, 1.0) ** 1.35
    t = t_far + (t_near - t_far) * (1.0 - depth)
    t = np.repeat(t, w, axis=1).astype(np.float32)

    if ripple > 0.0:
        noise = rng.standard_normal((h, w)).astype(np.float32)
        sigma = max(h, w) / 6.0
        noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=sigma, sigmaY=sigma)
        noise /= (np.abs(noise).max() + 1e-8)
        t = t + ripple * noise
    return np.clip(t, 0.01, 0.999).astype(np.float32)


def add_sensor_noise(frames: np.ndarray, gaussian_sigma: float = 0.0,
                     poisson_gain: Optional[float] = None, seed: int = 0) -> np.ndarray:
    out = np.asarray(frames, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if poisson_gain is not None and poisson_gain > 0:
        out = rng.poisson(np.clip(out, 0.0, 1.0) * poisson_gain).astype(np.float32) / poisson_gain
    if gaussian_sigma > 0:
        out = out + rng.normal(0.0, gaussian_sigma, size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def simulate(clear: np.ndarray, t_map: Union[float, np.ndarray] = 0.35,
             a_inf: ArrayLike = 0.85, p_a: float = 0.35,
             theta_a_deg: Union[float, np.ndarray] = 30.0,
             angles: Sequence[float] = (0.0, 45.0, 90.0, 135.0),
             gaussian_sigma: float = 0.0, poisson_gain: Optional[float] = None,
             quantize: bool = True, seed: int = 0) -> SimulationResult:
    gt = to_float_image(clear, "clear")
    if gt.ndim == 3 and gt.shape[2] == 1:
        gt = gt[..., 0]
    is_color = gt.ndim == 3
    h, w = gt.shape[:2]

    t = np.asarray(t_map, dtype=np.float32)
    t = np.full((h, w), float(t), np.float32) if t.ndim == 0 else t
    if t.shape != (h, w):
        raise ValueError(f"t_map {t.shape} vs image {(h, w)}")
    t = np.clip(t, 1e-4, 1.0)

    a_inf_arr = np.asarray(a_inf, dtype=np.float32).reshape(-1)
    if a_inf_arr.size == 1:
        a_inf_arr = np.full(gt.shape[2] if is_color else 1, float(a_inf_arr[0]), np.float32)
    elif is_color and a_inf_arr.size != gt.shape[2]:
        raise ValueError("a_inf channel count mismatch")
    if not 0.0 <= p_a <= 1.0:
        raise ValueError(f"p_a out of range: {p_a}")

    t_b = t[..., None] if is_color else t
    a_inf_b = a_inf_arr.reshape((1, 1, -1)) if is_color else a_inf_arr[0]

    direct = gt * t_b
    airlight = a_inf_b * (1.0 - t_b)
    total = direct + airlight
    pol = p_a * airlight

    th = np.deg2rad(np.asarray(angles, dtype=np.float32)).reshape(-1, 1, 1, 1)
    th_a_arr = np.asarray(theta_a_deg, dtype=np.float32)
    if th_a_arr.ndim == 2:
        if th_a_arr.shape != (h, w):
            raise ValueError(f"theta_a_map {th_a_arr.shape} vs image {(h, w)}")
        th_a = np.deg2rad(th_a_arr)[None, :, :, None]
        theta_map_out: Optional[np.ndarray] = th_a_arr
    else:
        th_a = np.deg2rad(float(th_a_arr))
        theta_map_out = None

    total_b = total[None] if is_color else total[None][..., None]
    pol_b = pol[None] if is_color else pol[None][..., None]
    frames = 0.5 * (total_b + pol_b * np.cos(2.0 * (th - th_a)))
    if not is_color:
        frames = frames[..., 0]
    frames = np.clip(frames, 0.0, 1.0).astype(np.float32)

    noisy = gaussian_sigma > 0 or (poisson_gain is not None and poisson_gain > 0)
    if noisy:
        frames = add_sensor_noise(frames, gaussian_sigma, poisson_gain, seed=seed)

    frame_u8 = {}
    if quantize:
        frame_u8 = {float(a): np.clip(np.round(frames[i] * 255.0), 0, 255).astype(np.uint8)
                    for i, a in enumerate(angles)}

    return SimulationResult(
        frames={float(a): frames[i] for i, a in enumerate(angles)},
        frames_u8=frame_u8,
        gt=gt,
        t_map=t,
        airlight=airlight,
        a_inf=a_inf_arr,
        p_a=float(p_a),
        theta_a_deg=float(np.mean(np.asarray(theta_a_deg, np.float32))),
        angles=tuple(float(a) for a in angles),
        noisy=noisy,
        theta_a_map=theta_map_out,
    )


def make_demo_scene(size: Tuple[int, int] = (512, 768), seed: int = 7) -> np.ndarray:
    asset = Path(__file__).resolve().parent / "assets" / "moraine_lake.jpg"
    if asset.exists():
        return to_float_image(imread_unicode(asset))
    return _synthetic_scene(size, seed)


def _synthetic_scene(size: Tuple[int, int] = (512, 768), seed: int = 7) -> np.ndarray:
    h, w = size
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / (h - 1)

    sky = np.stack([0.16 + 0.42 * v, 0.34 + 0.46 * v, 0.62 + 0.32 * v], axis=-1)
    img[:] = sky

    horizon = 0.42
    ridge1 = (0.40 + 0.06 * np.sin(xx / w * 7.0 + 0.8) + 0.03 * np.sin(xx / w * 17.0)).astype(np.float32)
    ridge2 = (0.46 + 0.05 * np.sin(xx / w * 5.0 + 2.4) + 0.02 * np.sin(xx / w * 23.0)).astype(np.float32)
    img[yy >= ridge1 * h] = np.array([0.30, 0.36, 0.42], np.float32)
    img[yy >= ridge2 * h] = np.array([0.24, 0.30, 0.34], np.float32)

    ground = yy >= horizon * h
    tex = rng.standard_normal((h, w)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 2.0) * 0.5 + cv2.GaussianBlur(tex, (0, 0), 9.0) * 0.9
    tex /= (np.abs(tex).max() + 1e-8)
    gcol = np.stack([0.42 + 0.10 * v, 0.36 + 0.06 * v, 0.28 + 0.04 * v], axis=-1)
    img[ground] = np.clip(gcol[ground] + 0.10 * tex[ground, None], 0, 1)

    cv2.circle(img, (int(w * 0.80), int(h * 0.16)), int(h * 0.055), (1.0, 0.93, 0.72), -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(w * 0.08), int(h * 0.50)), (int(w * 0.22), int(h * 0.80)),
                  (0.78, 0.24, 0.18), -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(w * 0.24), int(h * 0.58)), (int(w * 0.34), int(h * 0.80)),
                  (0.20, 0.52, 0.72), -1, cv2.LINE_AA)
    for k in range(4):
        y0 = int(h * (0.53 + 0.055 * k))
        for j in range(3):
            x0 = int(w * (0.10 + 0.042 * j))
            cv2.rectangle(img, (x0, y0), (x0 + int(w * 0.022), y0 + int(h * 0.028)),
                          (0.98, 0.88, 0.55), -1)
    cv2.circle(img, (int(w * 0.62), int(h * 0.64)), int(h * 0.085), (0.15, 0.68, 0.35), -1, cv2.LINE_AA)
    cv2.circle(img, (int(w * 0.62), int(h * 0.64)), int(h * 0.045), (0.95, 0.95, 0.92), -1, cv2.LINE_AA)

    cy, cx = int(h * 0.86), int(w * 0.80)
    cell, n = max(4, int(h * 0.022)), 6
    ny, nx = n * cell, n * cell
    py, px = np.mgrid[0:ny, 0:nx]
    checker = ((py // cell) + (px // cell)) % 2 == 0
    y1, x1 = min(h, cy + ny), min(w, cx + nx)
    sub = img[cy:y1, cx:x1]
    patched = np.where(checker[: y1 - cy, : x1 - cx][..., None],
                       np.array([0.92, 0.92, 0.90], np.float32), sub)
    img[cy:y1, cx:x1] = patched

    return np.clip(img, 0.0, 1.0).astype(np.float32)
