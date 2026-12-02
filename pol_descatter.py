from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from stokes_utils import EPS, StokesImage, as_gray

ArrayLike = Union[float, Sequence[float], np.ndarray]


@dataclass
class DescatterConfig:
    p_a: Optional[float] = None
    a_inf: Optional[ArrayLike] = None
    t0: float = 0.10

    airlight_filter: str = "hybrid"
    median_ksize: int = 5
    guided_radius: int = 24
    guided_eps: float = 2e-2
    gauss_sigma: float = 12.0

    bg_top_percent: float = 1.0
    bg_dark_ksize: int = 15
    bg_block: int = 48
    bg_var_percentile: float = 35.0
    a_inf_trim: float = 0.0
    p_percentile: float = 85.0
    p_bounds: Tuple[float, float] = (0.02, 0.95)
    bg_roi: Optional[Tuple[int, int, int, int]] = None

    denoise: str = "bilateral"
    denoise_strength: float = 0.06
    clip_output: bool = True

    def validate(self) -> None:
        if not 0.0 < self.t0 <= 1.0:
            raise ValueError(f"bad t0: {self.t0}")
        if self.airlight_filter not in ("raw", "median", "guided", "gaussian", "hybrid"):
            raise ValueError(f"bad airlight_filter: {self.airlight_filter}")
        if self.denoise not in ("none", "bilateral", "nlm"):
            raise ValueError(f"bad denoise: {self.denoise}")


@dataclass
class DescatterResult:
    J: np.ndarray
    A: np.ndarray
    t: np.ndarray
    a_inf: np.ndarray
    p_a: float
    p_a_auto: bool
    bg_mask: np.ndarray
    timings: Dict[str, float] = field(default_factory=dict)
    a_inf_src: str = "auto"

    @property
    def total_ms(self) -> float:
        return float(sum(self.timings.values()))


class _Timer:
    def __init__(self) -> None:
        self.timings: Dict[str, float] = {}
        self._t = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.timings[name] = (now - self._t) * 1e3
        self._t = now


def _gf_coeff(guide: np.ndarray, src: np.ndarray, radius: int, eps: float):
    guide = np.asarray(guide, dtype=np.float32)
    src = np.asarray(src, dtype=np.float32)
    if src.ndim == 3 and src.shape[2] == 1:
        src = src[..., 0]

    ksize = (2 * int(radius) + 1, 2 * int(radius) + 1)

    def box(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(np.ascontiguousarray(x), -1, ksize, normalize=True,
                             borderType=cv2.BORDER_REPLICATE)

    if src.ndim == 2:
        m_i, m_p = box(guide), box(src)
        var_i = np.maximum(box(guide * guide) - m_i * m_i, 0.0)
        cov = box(guide * src) - m_i * m_p
        a = cov / (var_i + float(eps))
        return a, m_p - a * m_i

    m_i = box(guide)[..., None]
    m_p = box(src)
    var_i = np.maximum(box(guide * guide)[..., None] - m_i * m_i, 0.0)
    cov = box(guide[..., None] * src) - m_i * m_p
    a = cov / (var_i + float(eps))
    return a, m_p - a * m_i


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 16,
                  eps: float = 1e-2, subsample: int = 2) -> np.ndarray:
    guide = np.asarray(guide, dtype=np.float32)
    src = np.asarray(src, dtype=np.float32)
    if src.ndim == 3 and src.shape[2] == 1:
        src = src[..., 0]

    s = max(1, int(subsample))
    if s > 1 and min(guide.shape) > 8 * s:
        h, w = guide.shape
        hh, ww = max(8, h // s), max(8, w // s)
        g_s = cv2.resize(guide, (ww, hh), interpolation=cv2.INTER_AREA)
        p_s = cv2.resize(src, (ww, hh), interpolation=cv2.INTER_AREA)
        a, b = _gf_coeff(g_s, p_s, max(1, int(radius) // s), eps)
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
        if src.ndim == 2:
            return a * guide + b
        return a * guide[..., None] + b

    a, b = _gf_coeff(guide, src, radius, eps)
    ks = (2 * int(radius) + 1, 2 * int(radius) + 1)

    def box(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(np.ascontiguousarray(x), -1, ks, normalize=True,
                             borderType=cv2.BORDER_REPLICATE)

    if src.ndim == 2:
        return box(a) * guide + box(b)
    return box(a) * guide[..., None] + box(b)


def find_background_mask(s0: np.ndarray, dark_ksize: int = 15, top_percent: float = 1.0,
                         block: int = 48, var_percentile: float = 35.0,
                         roi: Optional[Tuple[int, int, int, int]] = None
                         ) -> Tuple[np.ndarray, Dict[str, float]]:
    s0_arr = np.asarray(s0, np.float32)
    h, w = s0_arr.shape[:2]

    if roi is not None:
        x, y, rw, rh = (int(v) for v in roi)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + max(1, rw)), min(h, y + max(1, rh))
        mask = np.zeros((h, w), bool)
        mask[y0:y1, x0:x1] = True
        return mask, {"mode": "manual", "n": int(mask.sum())}

    if h < 8 or w < 8:
        return np.ones((h, w), bool), {"mode": "global", "n": h * w}

    lum = as_gray(s0_arr)
    dc = s0_arr.min(axis=-1) if s0_arr.ndim == 3 else s0_arr
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(dark_ksize), int(dark_ksize)))
    dc_er = cv2.erode(dc, k)

    thr = float(np.percentile(dc_er, 100.0 - float(top_percent)))
    mask = dc_er >= thr

    bs = int(block)
    gy, gx = h // bs, w // bs
    if gy >= 2 and gx >= 2:
        var = lum[: gy * bs, : gx * bs].reshape(gy, bs, gx, bs).var(axis=(1, 3))
        ok = (var <= np.percentile(var, var_percentile)).astype(np.uint8)
        ok = cv2.resize(ok, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        m2 = mask & ok
        if m2.sum() >= max(64, int(0.2 * mask.sum())):
            mask = m2

    if mask.sum() < 16:
        mask = dc_er >= float(np.percentile(dc_er, 99.9))

    ys = np.argwhere(mask)
    return mask, {
        "mode": "auto",
        "n": int(mask.sum()),
        "frac": float(mask.sum()) / float(h * w),
        "row_mean": float(ys[:, 0].mean()),
        "dark_thr": thr,
    }


def estimate_airlight_from_mask(s0: np.ndarray, mask: np.ndarray,
                                trim: float = 0.0) -> np.ndarray:
    s0 = np.asarray(s0, np.float32)
    mask = np.asarray(mask, bool)
    chans = [s0[..., c] for c in range(s0.shape[2])] if s0.ndim == 3 else [s0]
    out = []
    for ch in chans:
        vals = ch[mask]
        if vals.size < 16:
            vals = ch.ravel()
        if trim > 0.0:
            vals = vals[vals >= np.percentile(vals, float(trim))]
        out.append(float(vals.mean()) if vals.size else float(ch.max()))
    return np.asarray(out, np.float32)


def estimate_p_a(dolp_lum: np.ndarray, mask: np.ndarray, percentile: float = 85.0,
                 bounds: Tuple[float, float] = (0.02, 0.95)) -> float:
    d = np.asarray(dolp_lum, np.float32)
    d_s = cv2.medianBlur(d, 5) if min(d.shape) >= 5 else d
    vals = d_s[mask]
    if vals.size < 32:
        return float(np.clip(np.percentile(d_s, percentile), *bounds))
    return float(np.clip(np.percentile(vals, percentile), *bounds))


def estimate_p_a_by_search(stokes: StokesImage, a_inf: np.ndarray, t0: float, p0: float,
                           span: Tuple[float, float] = (0.75, 1.35), n: int = 9,
                           scale: float = 0.25, clip_penalty: float = 10.0
                           ) -> Tuple[float, Dict[str, float]]:
    small = _downsample_stokes(stokes, scale)
    s0 = small.s0
    pol = small.polarized_intensity
    guide = as_gray(s0)
    a_inf_lum = float(np.mean(np.asarray(a_inf, np.float32)))

    lo, hi = p0 * span[0], p0 * span[1]
    grid = np.linspace(max(lo, 0.02), min(hi, 0.95), int(n))

    scores: Dict[str, float] = {}
    for p in grid:
        a = guided_filter(guide, pol / max(float(p), 1e-3), radius=12, eps=2e-2)
        t = np.clip(1.0 - as_gray(a) / (a_inf_lum + EPS), t0, 1.0)
        j = np.clip((s0 - a) / (t[..., None] if s0.ndim == 3 else t), 0.0, 1.0)

        g = as_gray(j)
        clip_ratio = float(np.mean((g >= 0.995) | (g <= 0.005)))
        g_s = cv2.GaussianBlur(g, (0, 0), 1.2) if min(g.shape) >= 5 else g
        scores[f"{p:.3f}"] = float(_eme_small(g_s) / (1.0 + clip_penalty * clip_ratio))
    best = max(scores.items(), key=lambda kv: kv[1])[0]
    return float(best), scores


def _downsample_stokes(st: StokesImage, scale: float) -> StokesImage:
    if scale >= 1.0:
        return st

    def ds(x: np.ndarray) -> np.ndarray:
        h, w = x.shape[:2]
        return cv2.resize(x, (max(8, int(w * scale)), max(8, int(h * scale))),
                          interpolation=cv2.INTER_AREA)

    return StokesImage(ds(st.s0), ds(st.s1), ds(st.s2), st.angles, st.mode)


def _eme_small(img: np.ndarray, block: int = 8) -> float:
    g = as_gray(img)
    bh, bw = g.shape[0] // block, g.shape[1] // block
    if bh < 1 or bw < 1:
        return 0.0
    v = g[: bh * block, : bw * block].reshape(bh, block, bw, block)
    return float(np.mean(20.0 * np.log((v.max(axis=(1, 3)) + 1e-6) / (v.min(axis=(1, 3)) + 1e-6))))


def estimate_airlight_map(stokes: StokesImage, p_a: float, a_inf: np.ndarray,
                          cfg: DescatterConfig) -> np.ndarray:
    pol = stokes.polarized_intensity.astype(np.float32)
    dolp_lum = stokes.luminance().dolp

    a = pol / max(float(p_a), 1e-3)
    mode = cfg.airlight_filter

    if mode in ("median", "hybrid"):
        k = min(int(cfg.median_ksize) | 1, 5)
        if k >= 3:
            if a.ndim == 2:
                a = cv2.medianBlur(a, k)
            else:
                a = np.stack([cv2.medianBlur(a[..., c], k) for c in range(a.shape[2])], -1)

    if mode in ("guided", "hybrid"):
        d_mean = float(np.clip(dolp_lum.mean(), 0.0, 1.0))
        eps = float(cfg.guided_eps) * (1.0 + 3.0 * max(0.0, 0.15 - d_mean) / 0.15)
        a = guided_filter(as_gray(stokes.s0), a, radius=cfg.guided_radius, eps=eps)

    if mode == "gaussian":
        a = cv2.GaussianBlur(a, (0, 0), sigmaX=float(cfg.gauss_sigma),
                             sigmaY=float(cfg.gauss_sigma))

    a_max = np.asarray(a_inf, np.float32).reshape(-1) * (1.0 - cfg.t0) + 1e-4
    if a.ndim == 3:
        a_max = a_max.reshape(1, 1, -1)
    return np.clip(a, 0.0, a_max).astype(np.float32)


def recover_target(s0: np.ndarray, a: np.ndarray, a_inf: np.ndarray, t0: float,
                   clip: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    s0 = np.asarray(s0, np.float32)
    a = np.asarray(a, np.float32)
    a_inf_lum = float(np.mean(np.asarray(a_inf, np.float32).reshape(-1)))

    t = np.clip(1.0 - as_gray(a) / (a_inf_lum + EPS), t0, 1.0)
    j = (s0 - a) / (t[..., None] if s0.ndim == 3 else t)
    if clip:
        j = np.clip(j, 0.0, 1.0)
    return j.astype(np.float32), t.astype(np.float32)


def _estimate_noise_sigma(img: np.ndarray) -> float:
    lap = cv2.Laplacian(as_gray(img).astype(np.float32), cv2.CV_32F, ksize=3)
    mad = float(np.median(np.abs(lap - np.median(lap))))
    return 1.4826 * mad / np.sqrt(20.0)


def denoise_output(img: np.ndarray, cfg: DescatterConfig) -> np.ndarray:
    if cfg.denoise == "none":
        return img
    if cfg.denoise == "bilateral":
        sigma_est = _estimate_noise_sigma(img)
        sigma_c = float(np.clip(max(cfg.denoise_strength, 2.5 * sigma_est), 0.02, 0.25))
        return cv2.bilateralFilter(img.astype(np.float32), d=7, sigmaColor=sigma_c,
                                   sigmaSpace=7, borderType=cv2.BORDER_REFLECT)

    from skimage.restoration import denoise_nl_means

    x = img.astype(np.float32)
    h = float(np.clip(0.8 * _estimate_noise_sigma(x), 0.01, 0.10))
    if x.ndim == 3:
        return denoise_nl_means(x, h=h, fast_mode=True, patch_size=5,
                                patch_distance=6, channel_axis=-1).astype(np.float32)
    return denoise_nl_means(x, h=h, fast_mode=True, patch_size=5,
                            patch_distance=6).astype(np.float32)


def restore(stokes: StokesImage, cfg: Optional[DescatterConfig] = None,
            p_mode: str = "auto") -> DescatterResult:
    cfg = cfg or DescatterConfig()
    cfg.validate()
    timer = _Timer()

    s0 = stokes.s0
    dolp_lum = stokes.luminance().dolp

    bg_mask, bg_info = find_background_mask(
        s0, dark_ksize=cfg.bg_dark_ksize, top_percent=cfg.bg_top_percent,
        block=cfg.bg_block, var_percentile=cfg.bg_var_percentile, roi=cfg.bg_roi,
    )
    if cfg.a_inf is None:
        a_inf = estimate_airlight_from_mask(s0, bg_mask, cfg.a_inf_trim)
        a_inf_src = f"auto(dark top {cfg.bg_top_percent:.2f}%, n={bg_info.get('n', 0)})"
    else:
        a_inf = np.atleast_1d(np.asarray(cfg.a_inf, np.float32))
        if a_inf.size == 1 and s0.ndim == 3:
            a_inf = np.full(s0.shape[2], float(a_inf[0]), np.float32)
        a_inf_src = "manual"
    timer.lap("background")

    p_auto = cfg.p_a is None
    if p_mode == "manual":
        if cfg.p_a is None:
            raise ValueError("p_mode=manual requires cfg.p_a")
        p_a = float(cfg.p_a)
        p_auto = False
    elif cfg.p_a is not None:
        p_a = float(cfg.p_a)
        p_auto = False
    elif p_mode == "search":
        p0 = estimate_p_a(dolp_lum, bg_mask, cfg.p_percentile, cfg.p_bounds)
        p_a, _ = estimate_p_a_by_search(stokes, a_inf, cfg.t0, p0)
        p_auto = True
    else:
        p_a = estimate_p_a(dolp_lum, bg_mask, cfg.p_percentile, cfg.p_bounds)
        p_auto = True
    timer.lap("p_a")

    a = estimate_airlight_map(stokes, p_a, a_inf, cfg)
    timer.lap("airlight")

    j, t = recover_target(s0, a, a_inf, cfg.t0, cfg.clip_output)
    timer.lap("recover")

    if cfg.denoise != "none":
        j = denoise_output(j, cfg)
    timer.lap("denoise")

    return DescatterResult(
        J=j, A=a, t=t, a_inf=a_inf, p_a=p_a, p_a_auto=p_auto,
        bg_mask=bg_mask, timings=dict(timer.timings), a_inf_src=a_inf_src,
    )
