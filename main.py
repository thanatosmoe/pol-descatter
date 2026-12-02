from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

import metrics as M
from pol_descatter import DescatterConfig, DescatterResult, restore
from pol_simulator import SimulationResult, make_demo_scene, make_transmission_map, simulate
from stokes_utils import (StokesImage, aop_to_rgb, as_gray, dolp_mask, imread_unicode,
                          imwrite_unicode, normalize_for_display, setup_matplotlib,
                          stokes_from_angles, stokes_from_pair, to_3ch, to_float_image)

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy", ".npz")
CJK = False

STAGE_NAMES = {
    "background": "bg / A_inf",
    "p_a": "p_A",
    "airlight": "A(x)",
    "recover": "t, J",
    "denoise": "denoise",
}


def T(zh: str, en: str) -> str:
    return zh if CJK else en


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stokes 偏振去散射 (Schechner)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["sim", "real"], required=True)
    p.add_argument("--input", nargs="+", default=None)
    p.add_argument("--ref", default=None)
    p.add_argument("--pair", action="store_true")
    p.add_argument("--save-dir", default=None)

    g = p.add_argument_group("sim")
    g.add_argument("--t-near", type=float, default=0.72)
    g.add_argument("--t-far", type=float, default=0.10)
    g.add_argument("--horizon", type=float, default=0.40)
    g.add_argument("--a-inf", default="0.86,0.88,0.92")
    g.add_argument("--p-a", type=float, default=0.34)
    g.add_argument("--theta-a", type=float, default=45.0)
    g.add_argument("--theta-a-grad", type=float, default=35.0)
    g.add_argument("--noise", type=float, default=0.008)
    g.add_argument("--poisson-gain", type=float, default=None)
    g.add_argument("--seed", type=int, default=0)

    a = p.add_argument_group("algorithm")
    a.add_argument("--p-mode", choices=["auto", "search", "manual"], default="auto")
    a.add_argument("--p-a-est", type=float, default=None)
    a.add_argument("--a-inf-est", default=None)
    a.add_argument("--t0", type=float, default=0.08)
    a.add_argument("--filter", choices=["raw", "median", "guided", "gaussian", "hybrid"],
                   default="hybrid")
    a.add_argument("--guided-radius", type=int, default=24)
    a.add_argument("--guided-eps", type=float, default=0.02)
    a.add_argument("--denoise", choices=["none", "bilateral", "nlm"], default="bilateral")
    a.add_argument("--denoise-strength", type=float, default=0.06)
    a.add_argument("--bg-roi", default=None)

    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--no-save-frames", action="store_true")
    return p.parse_args(argv)


def parse_vec(text: Optional[str]) -> Optional[np.ndarray]:
    if text is None:
        return None
    vals = [float(v) for v in re.split(r"[,\s]+", text.strip()) if v]
    return np.asarray(vals, np.float32) if vals else None


def parse_roi(text: Optional[str]) -> Optional[Tuple[int, int, int, int]]:
    if not text:
        return None
    vals = [int(float(v)) for v in re.split(r"[,\s]+", text.strip()) if v]
    if len(vals) != 4:
        raise ValueError("--bg-roi needs x,y,w,h")
    return tuple(vals)


def _angle_of(path: Path) -> Optional[float]:
    m = re.search(r"(?<!\d)(0|45|90|135)(?!\d)", path.stem)
    return float(m.group(1)) if m else None


def load_real_frames(items: Sequence[str], pair: bool = False):
    paths: List[Path] = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            paths.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT))
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(it)

    if pair:
        if len(paths) != 2:
            raise ValueError("--pair needs exactly 2 images")
        return {"max": imread_unicode(paths[0]), "min": imread_unicode(paths[1])}, "pair"

    if len(paths) == 1 and paths[0].suffix.lower() in (".npy", ".npz"):
        data = np.load(paths[0])
        if isinstance(data, np.lib.npyio.NpzFile):
            data = data[list(data.keys())[0]]
        arr = np.asarray(data)
        if arr.ndim == 4:
            if arr.shape[-1] == 4:
                pass
            elif arr.shape[0] == 4:
                arr = np.moveaxis(arr, 0, -1)
            else:
                raise ValueError(f"unexpected 4-D stack: {arr.shape}")
            print("[!] color stack detected, using luminance")
            arr = np.stack([as_gray(to_float_image(arr[..., i])) for i in range(4)], axis=-1)
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        elif arr.ndim == 3 and arr.shape[0] == 4:
            arr = np.moveaxis(arr, 0, -1)
        if not (arr.ndim == 3 and arr.shape[2] == 4):
            raise ValueError(f"expect (H,W,4) or (4,H,W), got {arr.shape}")
        return {float(a): arr[..., i] for i, a in enumerate((0, 45, 90, 135))}, "stack4"

    if len(paths) != 4:
        raise ValueError(f"need 4 polarization images, got {len(paths)}")

    angs = [_angle_of(p) for p in paths]
    if sorted(a for a in angs if a is not None) == [0.0, 45.0, 90.0, 135.0]:
        order = np.argsort([float(a) for a in angs])
        paths = [paths[i] for i in order]
        print("[i] sorted by angle in filename")
    else:
        print("[!] angle not found in filenames, using given order as 0/45/90/135")

    return {float(a): imread_unicode(p) for a, p in zip((0, 45, 90, 135), paths)}, "dofp4"


def print_header(args: argparse.Namespace, stokes: StokesImage, extra: str) -> List[str]:
    h, w = stokes.s0.shape[:2]
    ch = stokes.s0.shape[2] if stokes.s0.ndim == 3 else 1
    return [
        "=" * 72,
        f"pol-descatter | {args.mode} | {w}x{h} | {ch}ch | {stokes.mode}",
        f"{extra}",
        "=" * 72,
    ]


def print_timings(timings: Dict[str, float], stokes_ms: float, total_ms: float) -> List[str]:
    lines = ["", "-- timing " + "-" * 50, f"  {'stokes':<20}{stokes_ms:9.2f} ms"]
    for k, v in timings.items():
        lines.append(f"  {STAGE_NAMES.get(k, k):<20}{v:9.2f} ms")
    lines.append(f"  {'-' * 30}")
    lines.append(f"  {'total':<20}{total_ms:9.2f} ms")
    return lines


def print_params(res: DescatterResult, sim: Optional[SimulationResult], t0: float) -> List[str]:
    lines = ["", "-- params " + "-" * 50]
    ai = ", ".join(f"{v:.3f}" for v in np.asarray(res.a_inf, np.float32))
    lines.append(f"  A_inf  [{ai}]")
    lines.append(f"         {res.a_inf_src}")
    lines.append(f"  p_A    {res.p_a:.3f} ({'auto' if res.p_a_auto else 'manual'})")
    lines.append(f"  t(x)   {res.t.min():.3f} ~ {res.t.max():.3f}  (t0={t0:.2f})")
    if sim is not None:
        gt_ai = ", ".join(f"{v:.3f}" for v in np.atleast_1d(sim.a_inf))
        ta = f"{sim.theta_a_deg:.1f}"
        if sim.theta_a_map is not None:
            ta += f" ({sim.theta_a_map.min():.1f}~{sim.theta_a_map.max():.1f})"
        lines.append(f"  truth  A_inf [{gt_ai}]  p_A {sim.p_a:.3f}  th {ta} deg")
    return lines


def print_metrics(ev: Dict[str, Dict[str, float]], note: str = "") -> List[str]:
    keys = ["PSNR", "SSIM", "EME", "Entropy", "Michelson", "LocalMichelson"]
    names = {"PSNR": "PSNR (dB)", "SSIM": "SSIM", "EME": "EME (dB)", "Entropy": "entropy (bit)",
             "Michelson": "Michelson", "LocalMichelson": "local Michelson"}
    lines = ["", "-- metrics " + "-" * 49]
    lines.append(f"  {'':<18}{'S0':>12}{'J':>12}{'gain':>16}")
    lines.append("  " + "-" * 56)
    for k in keys:
        if k not in ev["after"]:
            continue
        b, a, g = ev["before"][k], ev["after"][k], ev["gain"][k]
        gtxt = f"{g:+.3f}" if k in ("PSNR", "SSIM") else f"x{g:.2f} ({(g - 1) * 100:+.0f}%)"
        lines.append(f"  {names[k]:<18}{b:>12.4f}{a:>12.4f}{gtxt:>16}")
    if note:
        lines.append(f"  {note}")
    return lines


def plot_comparison(stokes: StokesImage, res: DescatterResult, gt: Optional[np.ndarray],
                    sim: Optional[SimulationResult], ev: Dict[str, Dict[str, float]],
                    out_png: Path, dpi: int = 150) -> None:
    st = stokes.luminance()
    s0 = to_3ch(stokes.s0)
    dolp = st.dolp
    aop_deg = st.aop_deg
    thr = 0.04
    aop_show = np.ma.masked_where(~dolp_mask(dolp, thr), aop_deg)

    a_lum = as_gray(res.A)
    j_img = to_3ch(res.J) if res.J.ndim == 3 else res.J
    dvmax = max(0.05, float(np.percentile(dolp, 99.5)))
    avmax = max(1e-3, float(np.percentile(a_lum, 99.5)))

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.4))
    axes = axes.ravel()

    ax = axes[0]
    im0 = ax.imshow(s0)
    ax.set_title(T("总光强 $S_0$", "$S_0$ (degraded)"), fontsize=13)
    _add_mask_contour(ax, res.bg_mask)
    if sim is not None:
        ax.text(0.02, 0.02, f"PSNR {ev['before']['PSNR']:.2f} dB\nSSIM {ev['before']['SSIM']:.3f}",
                transform=ax.transAxes, color="w", fontsize=9, va="bottom",
                bbox=dict(fc="k", alpha=0.45, ec="none"))
    ax.axis("off")
    fig.colorbar(im0, ax=ax, fraction=0.042, pad=0.02)

    ax = axes[1]
    im1 = ax.imshow(dolp, cmap="inferno", vmin=0.0, vmax=dvmax)
    ax.set_title(T("线偏振度 $DoLP$", "DoLP"), fontsize=12)
    ax.axis("off")
    fig.colorbar(im1, ax=ax, fraction=0.042, pad=0.02)

    ax = axes[2]
    if stokes.mode == "pair":
        ax.imshow(np.zeros_like(dolp), cmap="gray", vmin=0, vmax=1)
        ax.text(0.5, 0.5, T("正交对模式\nAoP 不可测", "pair mode:\nAoP unavailable"),
                transform=ax.transAxes, ha="center", va="center", fontsize=13, color="0.35")
        ax.set_title(T("偏振角 $AoP$", "AoP"), fontsize=12)
        ax.axis("off")
    else:
        im2 = ax.imshow(aop_show, cmap="twilight", vmin=-90, vmax=90)
        ax.set_title(T(f"偏振角 $AoP$ (DoLP>{thr:.2f})", "AoP"), fontsize=12)
        ax.axis("off")
        cb = fig.colorbar(im2, ax=ax, fraction=0.042, pad=0.02)
        cb.set_label("deg", fontsize=9)

    ax = axes[3]
    im3 = ax.imshow(a_lum, cmap="viridis", vmin=0.0, vmax=avmax)
    ax.set_title(T("后向散射光 $A(x)$", "airlight $A(x)$"), fontsize=12)
    ax.axis("off")
    fig.colorbar(im3, ax=ax, fraction=0.042, pad=0.02)

    ax = axes[4]
    ax.imshow(j_img)
    ax.set_title(T("复原结果 $J$", "restored $J$"), fontsize=13)
    if sim is not None:
        ax.text(0.02, 0.02,
                f"PSNR {ev['after']['PSNR']:.2f} dB ({ev['gain']['PSNR']:+.2f})\n"
                f"SSIM {ev['after']['SSIM']:.3f} ({ev['gain']['SSIM']:+.3f})\n"
                f"EME x{ev['gain']['EME']:.2f}",
                transform=ax.transAxes, color="w", fontsize=9, va="bottom",
                bbox=dict(fc="k", alpha=0.45, ec="none"))
    ax.axis("off")

    ax = axes[5]
    if gt is not None:
        ax.imshow(to_3ch(gt))
        ax.set_title(T("真值", "ground truth"), fontsize=13)
        ax.axis("off")
    else:
        im6 = ax.imshow(res.t, cmap="magma", vmin=0.0, vmax=1.0)
        ax.set_title(T("透射率 $t(x)$", "transmission $t(x)$"), fontsize=12)
        ax.axis("off")
        fig.colorbar(im6, ax=ax, fraction=0.042, pad=0.02)

    for ax in axes:
        for sp in ax.spines.values():
            sp.set_visible(False)

    sub = f"A_inf={np.round(res.a_inf, 3)}  p_A={res.p_a:.3f}"
    if sim is not None:
        sub += f" (gt {sim.p_a:.2f})"
    sub += (f"  t=[{res.t.min():.2f},{res.t.max():.2f}]  "
            f"{stokes.s0.shape[1]}x{stokes.s0.shape[0]}")

    fig.suptitle(T("偏振去散射复原结果", "polarization de-scattering"), fontsize=17, y=0.985)
    fig.text(0.5, 0.028, sub, ha="center", fontsize=9, color="0.35")
    fig.subplots_adjust(left=0.02, right=0.985, top=0.905, bottom=0.055,
                        wspace=0.06, hspace=0.13)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _add_mask_contour(ax, mask: np.ndarray, color: str = "#00e5ff") -> None:
    m = np.asarray(mask, np.float32)
    if m.max() <= 0 or m.min() > 0:
        return
    if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
        return
    ax.contour(m, levels=[0.5], colors=[color], linewidths=1.0, alpha=0.9)


def build_config(args: argparse.Namespace) -> DescatterConfig:
    return DescatterConfig(
        p_a=args.p_a_est,
        a_inf=parse_vec(args.a_inf_est),
        t0=args.t0,
        airlight_filter=args.filter,
        guided_radius=args.guided_radius,
        guided_eps=args.guided_eps,
        denoise=args.denoise,
        denoise_strength=args.denoise_strength,
        bg_roi=parse_roi(args.bg_roi),
    )


def run(args: argparse.Namespace) -> None:
    global CJK
    CJK = setup_matplotlib(cjk=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.save_dir) if args.save_dir else Path("results") / f"{args.mode}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_config(args)
    sim: Optional[SimulationResult] = None
    gt: Optional[np.ndarray] = None

    if args.mode == "sim":
        clear = to_float_image(imread_unicode(args.input[0])) if args.input else make_demo_scene()
        if args.input is None:
            print("[i] no --input, using built-in demo scene")
        if clear.ndim == 3 and clear.shape[2] == 4:
            clear = clear[..., :3]

        h, w = clear.shape[:2]
        t_map = make_transmission_map((h, w), args.t_near, args.t_far, args.horizon,
                                      seed=args.seed)
        a_inf = parse_vec(args.a_inf)
        if a_inf is None:
            a_inf = np.array([0.88, 0.90, 0.94], np.float32)

        if abs(args.theta_a_grad) > 1e-6:
            xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            theta_field = args.theta_a + args.theta_a_grad * (0.75 * xs + 0.25 * ys)
        else:
            theta_field = args.theta_a

        sim = simulate(clear, t_map=t_map, a_inf=a_inf, p_a=args.p_a,
                       theta_a_deg=theta_field, gaussian_sigma=args.noise,
                       poisson_gain=args.poisson_gain, seed=args.seed)
        frames = sim.frame_bundle(use_u8=True)
        gt = sim.gt

        if not args.no_save_frames:
            fdir = out_dir / "frames"
            for ang, img in sim.frames_u8.items():
                imwrite_unicode(fdir / f"I{int(ang)}.png", img)
            imwrite_unicode(out_dir / "ground_truth.png", gt)
            print(f"[i] frames saved: {fdir}")

        t0_ = time.perf_counter()
        st = stokes_from_angles(frames[0.0], frames[45.0], frames[90.0], frames[135.0])
        stokes_ms = (time.perf_counter() - t0_) * 1e3
        extra = (f"scene {w}x{h} | t [{sim.t_map.min():.2f},{sim.t_map.max():.2f}] | "
                 f"A_inf {np.round(sim.a_inf, 3)} | p_A {sim.p_a:.2f} | "
                 f"theta_A {sim.theta_a_deg:.0f}"
                 + (f" +/- {abs(args.theta_a_grad):.0f}" if sim.theta_a_map is not None else ""))
    else:
        if not args.input:
            raise SystemExit("--mode real needs --input")
        frames, kind = load_real_frames(args.input, args.pair)
        t0_ = time.perf_counter()
        if kind == "pair":
            st = stokes_from_pair(frames["max"], frames["min"])
        else:
            st = stokes_from_angles(frames[0.0], frames[45.0], frames[90.0], frames[135.0])
        stokes_ms = (time.perf_counter() - t0_) * 1e3
        if args.ref:
            gt = to_float_image(imread_unicode(args.ref), "ref")
        extra = f"input {args.input[0] if len(args.input) > 2 else args.input} | {kind}"
        imwrite_unicode(out_dir / "s0_input.png", to_3ch(st.s0))

    t1_ = time.perf_counter()
    res = restore(st, cfg, p_mode=args.p_mode if cfg.p_a is None else "manual")
    total_ms = (time.perf_counter() - t1_) * 1e3 + stokes_ms

    ev = M.evaluate(st.s0, res.J, gt=gt)

    log: List[str] = []
    log += print_header(args, st, extra)
    log += print_params(res, sim, cfg.t0)
    log += print_timings(res.timings, stokes_ms, total_ms)
    log += print_metrics(ev, note="" if gt is not None else "  (no reference: PSNR/SSIM skipped)")

    imwrite_unicode(out_dir / "s0.png", to_3ch(st.s0))
    imwrite_unicode(out_dir / "dolp.png", normalize_for_display(st.dolp, 0, 99.5))
    imwrite_unicode(out_dir / "aop_rgb.png", aop_to_rgb(st.aop, st.dolp, st.s0))
    imwrite_unicode(out_dir / "airlight_A.png", normalize_for_display(as_gray(res.A), 0, 99.5))
    imwrite_unicode(out_dir / "transmission_t.png", res.t)
    imwrite_unicode(out_dir / "restored_J.png", res.J)
    if gt is not None and args.mode == "real":
        imwrite_unicode(out_dir / "ground_truth_ref.png", gt)

    fig_path = out_dir / "comparison.png"
    plot_comparison(st, res, gt, sim, ev, fig_path, dpi=args.dpi)

    log += ["", "-- files " + "-" * 51]
    log += [f"  {f}" for f in sorted(out_dir.rglob("*")) if f.is_file()]
    log.append(f"\n[i] figure: {fig_path}")

    text = "\n".join(log)
    print(text)
    (out_dir / "report.txt").write_text(text, encoding="utf-8")

    if args.mode == "sim":
        print(f"\n[i] round-trip check: python main.py --mode real --input {out_dir / 'frames'}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
