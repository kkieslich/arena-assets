"""Scan-agnostic top-down 0.30 m 4-rib tactile paving extraction via compact-support Gabor quadrature and orientation-consistent graph linking."""

from __future__ import annotations

import collections
import importlib.util
import math
from collections.abc import Callable, Sequence

import attrs
import numpy as np


@attrs.frozen
class TactileConfig:
    """Configurable geometric and photometric parameters for top-down multi-rib tactile paving extraction."""

    pixel_m: float = 0.02
    strip_width_m: float = 0.30
    rib_wavelength_m: float = 0.078
    n_angles: int = 12
    min_strip_lum_ratio: float = 0.78
    min_crest_lum_ratio: float = 0.885
    max_saturation: float = 0.25
    min_rib_alignment_cos: float = 0.85
    min_seed_span_m: float = 0.60
    min_spine_length_m: float = 3.60
    min_backbone_length_m: float = 4.20
    max_bridge_gap_m: float = 18.0
    junction_snap_m: float = 4.60
    simplify_tol_m: float = 0.06
    min_semantic_prob: float = 0.40


@attrs.frozen
class TactilePolyline:
    """One extracted floor tactile guidance polyline in world coordinates."""

    name: str
    path: list[tuple[float, float]]
    width: float = 0.30
    kind: str = "guidance"
    length_m: float = 0.0
    mean_rib_score: float = 0.0
    semantic_prob: float = 1.0


SemanticPatchScorer = Callable[[np.ndarray, Sequence[tuple[float, float]]], float]
WallSegment2D = tuple[tuple[float, float], tuple[float, float]]


def _box_mean_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Exact 2D box-filter mean of radius `r` (`(2r+1)x(2r+1)` window) via integral images in pure NumPy."""
    if radius <= 0:
        return arr.astype(np.float32, copy=True)
    h, w = arr.shape
    k = 2 * radius + 1
    padded = np.pad(arr.astype(np.float64), radius, mode="edge")
    integ = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    sums = integ[k : k + h, k : k + w] - integ[:h, k : k + w] - integ[k : k + h, :w] + integ[:h, :w]
    return (sums / float(k * k)).astype(np.float32)


def _max_filter_float_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """2D maximum filter of square radius `r` on a float32 image in pure NumPy."""
    if radius <= 0:
        return arr.astype(np.float32, copy=True)
    h, w = arr.shape
    padded = np.pad(arr.astype(np.float32), radius, mode="edge")
    out = arr.astype(np.float32, copy=True)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out = np.maximum(out, padded[dy : dy + h, dx : dx + w])
    return out


def _max_filter_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary 2D dilation with square radius `r` via separable box sum."""
    if radius <= 0:
        return mask.copy()
    return _box_mean_2d(mask.astype(np.float32), radius) > 1e-6


def _binary_close_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary morphological closing (dilation followed by erosion) with square radius `r`."""
    if radius <= 0:
        return mask.copy()
    dil = _max_filter_2d(mask, radius)
    return ~_max_filter_2d(~dil, radius)


def _fft_conv2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Fast 2D spatial correlation (matching `F.conv2d` with replicate padding) via real FFT in pure NumPy."""
    h, w = img.shape
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img.astype(np.float32), ((ph, ph), (pw, pw)), mode="edge")
    oh, ow = padded.shape
    fh = 1 << (oh + kh - 1).bit_length()
    fw = 1 << (ow + kw - 1).bit_length()
    f_img = np.fft.rfft2(padded, s=(fh, fw))
    f_ker = np.fft.rfft2(kernel[::-1, ::-1].astype(np.float32), s=(fh, fw))
    conv = np.fft.irfft2(f_img * f_ker, s=(fh, fw))
    y0 = kh - 1
    x0 = kw - 1
    return conv[y0 : y0 + h, x0 : x0 + w].astype(np.float32)


def compute_tactile_rib_response(
    rgb_img: np.ndarray,
    valid_floor: np.ndarray,
    config: TactileConfig | None = None,
    *,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multi-orientation compact-support 4-rib Gabor quadrature response map and winning rib angle index map.

    Returns `(response_map, angle_index_map)` of shape `(H, W)`, where `angle_index_map` holds `k in [0, n_angles)`
    corresponding to image-space rib direction `theta_k = k * pi / n_angles` (`u = x*cos(theta) + y*sin(theta)`).
    Uses PyTorch GPU/CPU `conv2d` when `torch` is installed, with an equivalent pure-NumPy FFT fallback.
    """
    cfg = config or TactileConfig()
    rgb = np.asarray(rgb_img, dtype=np.float32)
    valid = np.asarray(valid_floor, dtype=bool)
    h, w, _ = rgb.shape
    scale = 0.02 / cfg.pixel_m
    wavelength_px = cfg.rib_wavelength_m / cfg.pixel_m
    omega = 2.0 * math.pi / wavelength_px
    sigma_n = 1.30 / scale
    sigma_u = 1.85 / scale
    strip_scale = cfg.strip_width_m / 0.30

    if importlib.util.find_spec("torch") is not None:
        import torch
        import torch.nn.functional as F

        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        rgb_t = torch.from_numpy(rgb).to(dev)
        lum = (0.299 * rgb_t[..., 0] + 0.587 * rgb_t[..., 1] + 0.114 * rgb_t[..., 2]).unsqueeze(0).unsqueeze(0)
        c_max = rgb_t.max(dim=-1).values
        c_min = rgb_t.min(dim=-1).values
        sat = ((c_max - c_min) / (c_max + 1e-4)).unsqueeze(0).unsqueeze(0)

        lum_ds = F.avg_pool2d(lum, kernel_size=4, stride=4) if min(h, w) >= 16 else lum
        bg_ds = F.avg_pool2d(F.pad(lum_ds, (12, 12, 12, 12), mode="replicate"), kernel_size=25, stride=1)
        lum_bg = F.interpolate(bg_ds, size=(h, w), mode="bilinear", align_corners=False)

        lum_15 = F.avg_pool2d(F.pad(lum, (7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1)
        lum_crest = F.max_pool2d(F.pad(lum, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        lum_crest_15 = F.avg_pool2d(F.pad(lum_crest, (7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1)

        g7 = torch.arange(-3, 4, device=dev, dtype=torch.float32) / scale
        yy7, xx7 = torch.meshgrid(g7, g7, indexing="ij")
        g23 = (torch.arange(-11, 12, device=dev, dtype=torch.float32) * 2.0) / scale
        yy23, xx23 = torch.meshgrid(g23, g23, indexing="ij")

        pool2 = min(h, w) >= 8
        h2, w2 = (h // 2, w // 2) if pool2 else (h, w)
        lum_2 = F.avg_pool2d(lum, kernel_size=2, stride=2) if pool2 else lum
        lum_15_2 = F.avg_pool2d(lum_15, kernel_size=2, stride=2) if pool2 else lum_15
        lum_bg_2 = F.avg_pool2d(lum_bg, kernel_size=2, stride=2) if pool2 else lum_bg
        best_resp_2 = torch.zeros((h2, w2), device=dev, dtype=torch.float32)
        best_ang_2 = torch.zeros((h2, w2), device=dev, dtype=torch.uint8)
        lum_pad = F.pad(lum, (3, 3, 3, 3), mode="replicate")

        for k in range(cfg.n_angles):
            theta = k * math.pi / cfg.n_angles
            ux, uy = math.cos(theta), math.sin(theta)
            nx, ny = -uy, ux

            u7 = xx7 * ux + yy7 * uy
            n7 = xx7 * nx + yy7 * ny
            env_par = torch.exp(-0.5 * ((n7 / sigma_n) ** 2 + (u7 / sigma_u) ** 2))
            k_cos = env_par * torch.cos(omega * n7)
            k_cos = (k_cos - k_cos.mean()) / (k_cos.abs().sum() + 1e-8)
            k_sin = env_par * torch.sin(omega * n7)
            k_sin = (k_sin - k_sin.mean()) / (k_sin.abs().sum() + 1e-8)

            env_ort = torch.exp(-0.5 * ((u7 / sigma_n) ** 2 + (n7 / sigma_u) ** 2))
            k_cos_o = env_ort * torch.cos(omega * u7)
            k_cos_o = (k_cos_o - k_cos_o.mean()) / (k_cos_o.abs().sum() + 1e-8)
            k_sin_o = env_ort * torch.sin(omega * u7)
            k_sin_o = (k_sin_o - k_sin_o.mean()) / (k_sin_o.abs().sum() + 1e-8)

            gk = torch.stack([k_cos, k_sin, k_cos_o, k_sin_o], dim=0).unsqueeze(1)
            resp4 = F.conv2d(lum_pad, gk)
            q_par = torch.hypot(resp4[:, 0:1], resp4[:, 1:2])
            q_ort = torch.hypot(resp4[:, 2:3], resp4[:, 3:4])
            e_rib = torch.clamp(q_par - 0.65 * q_ort, min=0.0)
            e_rib_2 = F.avg_pool2d(e_rib, kernel_size=2, stride=2) if pool2 else e_rib

            u23 = xx23 * ux + yy23 * uy
            n23 = xx23 * nx + yy23 * ny
            along_ok = u23.abs() <= 20.0
            k_in_l = (along_ok & (n23 >= -7.8 * strip_scale) & (n23 <= -4.2 * strip_scale)).float()
            k_ctr = (along_ok & (n23.abs() <= 2.2 * strip_scale)).float()
            k_in_r = (along_ok & (n23 >= 4.2 * strip_scale) & (n23 <= 7.8 * strip_scale)).float()
            k_out_l = (along_ok & (n23 >= -20.5 * strip_scale) & (n23 <= -10.0 * strip_scale)).float()
            k_out_r = (along_ok & (n23 >= 10.0 * strip_scale) & (n23 <= 20.5 * strip_scale)).float()

            kernels = torch.stack([k_in_l, k_ctr, k_in_r, k_out_l, k_out_r], dim=0)
            kernels = kernels / (kernels.sum(dim=(-1, -2), keepdim=True) + 1e-8)
            bands = F.conv2d(F.pad(e_rib_2, (11, 11, 11, 11), mode="replicate"), kernels.unsqueeze(1))[0]
            e_in_l, e_ctr, e_in_r, e_out_l, e_out_r = bands[0], bands[1], bands[2], bands[3], bands[4]

            flank_lums = F.conv2d(F.pad(lum_2, (11, 11, 11, 11), mode="replicate"), kernels[3:5].unsqueeze(1))[0]
            lum_fl_l, lum_fl_r = flank_lums[0], flank_lums[1]

            core = torch.minimum(e_ctr, torch.minimum(e_in_l, e_in_r))
            fl_min = torch.minimum(e_out_l, e_out_r)
            fl_max = torch.maximum(e_out_l, e_out_r)
            score = torch.clamp(core - 1.15 * fl_min - 0.80 * fl_max, min=0.0)

            is_wide_grating_or_dark_border = (fl_max > 0.65 * core) | ((lum_15_2[0, 0] < 0.905 * lum_bg_2[0, 0]) & (torch.minimum(lum_fl_l, lum_fl_r) < 0.885 * lum_bg_2[0, 0]) & (fl_max > 0.42 * core))
            score = torch.where(is_wide_grating_or_dark_border, torch.zeros_like(score), score)
            both_flanks_dark = torch.maximum(lum_fl_l, lum_fl_r) < (0.89 * lum_bg_2[0, 0])
            score = torch.where(both_flanks_dark, score * 0.55, score)
            score = score / (0.035 * lum_bg_2[0, 0] + 1.2)

            better = score > best_resp_2
            best_resp_2 = torch.where(better, score, best_resp_2)
            best_ang_2 = torch.where(better, torch.tensor(k, device=dev, dtype=torch.uint8), best_ang_2)

        best_resp = F.interpolate(best_resp_2[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        best_ang = F.interpolate(best_ang_2[None, None].float(), size=(h, w), mode="nearest")[0, 0].to(torch.uint8)
        valid_t = torch.from_numpy(valid).to(dev)
        keep_mask = valid_t & (lum_bg[0, 0] >= 40.0) & (lum_15[0, 0] >= cfg.min_strip_lum_ratio * lum_bg[0, 0]) & (lum_crest_15[0, 0] >= cfg.min_crest_lum_ratio * lum_bg[0, 0]) & (sat[0, 0] < cfg.max_saturation)
        best_resp = torch.where(keep_mask, best_resp, torch.zeros_like(best_resp))
        return best_resp.cpu().numpy(), best_ang.cpu().numpy()

    # Pure-NumPy FFT fallback for base CPU environments without `torch`
    lum_np = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    c_max_np = rgb.max(axis=-1)
    c_min_np = rgb.min(axis=-1)
    sat_np = (c_max_np - c_min_np) / (c_max_np + 1e-4)

    lum_bg_np = _box_mean_2d(lum_np, 48)
    lum_15_np = _box_mean_2d(lum_np, 7)
    lum_crest_15_np = _box_mean_2d(_max_filter_float_2d(lum_np, 2), 7)

    g7_np = np.arange(-3, 4, dtype=np.float32) / scale
    yy7_np, xx7_np = np.meshgrid(g7_np, g7_np, indexing="ij")
    g45_np = np.arange(-22, 23, dtype=np.float32) / scale
    yy45_np, xx45_np = np.meshgrid(g45_np, g45_np, indexing="ij")
    best_resp_np = np.zeros((h, w), dtype=np.float32)
    best_ang_np = np.zeros((h, w), dtype=np.uint8)

    for k in range(cfg.n_angles):
        theta = k * math.pi / cfg.n_angles
        ux, uy = math.cos(theta), math.sin(theta)
        nx, ny = -uy, ux

        u7_np = xx7_np * ux + yy7_np * uy
        n7_np = xx7_np * nx + yy7_np * ny
        env_p = np.exp(-0.5 * ((n7_np / sigma_n) ** 2 + (u7_np / sigma_u) ** 2))
        kc = env_p * np.cos(omega * n7_np)
        kc = (kc - kc.mean()) / (np.abs(kc).sum() + 1e-8)
        ks = env_p * np.sin(omega * n7_np)
        ks = (ks - ks.mean()) / (np.abs(ks).sum() + 1e-8)

        env_o = np.exp(-0.5 * ((u7_np / sigma_n) ** 2 + (n7_np / sigma_u) ** 2))
        kco = env_o * np.cos(omega * u7_np)
        kco = (kco - kco.mean()) / (np.abs(kco).sum() + 1e-8)
        kso = env_o * np.sin(omega * u7_np)
        kso = (kso - kso.mean()) / (np.abs(kso).sum() + 1e-8)

        qp = np.hypot(_fft_conv2d(lum_np, kc), _fft_conv2d(lum_np, ks))
        qo = np.hypot(_fft_conv2d(lum_np, kco), _fft_conv2d(lum_np, kso))
        e_rib_np = np.maximum(qp - 0.65 * qo, 0.0)

        u45 = xx45_np * ux + yy45_np * uy
        n45 = xx45_np * nx + yy45_np * ny
        along_ok = np.abs(u45) <= 20.0
        k_in_l = (along_ok & (n45 >= -7.8 * strip_scale) & (n45 <= -4.2 * strip_scale)).astype(np.float32)
        k_ctr = (along_ok & (np.abs(n45) <= 2.2 * strip_scale)).astype(np.float32)
        k_in_r = (along_ok & (n45 >= 4.2 * strip_scale) & (n45 <= 7.8 * strip_scale)).astype(np.float32)
        k_out_l = (along_ok & (n45 >= -20.5 * strip_scale) & (n45 <= -10.0 * strip_scale)).astype(np.float32)
        k_out_r = (along_ok & (n45 >= 10.0 * strip_scale) & (n45 <= 20.5 * strip_scale)).astype(np.float32)

        k_out_l_n = k_out_l / (k_out_l.sum() + 1e-8)
        k_out_r_n = k_out_r / (k_out_r.sum() + 1e-8)
        e_in_l = _fft_conv2d(e_rib_np, k_in_l / (k_in_l.sum() + 1e-8))
        e_ctr = _fft_conv2d(e_rib_np, k_ctr / (k_ctr.sum() + 1e-8))
        e_in_r = _fft_conv2d(e_rib_np, k_in_r / (k_in_r.sum() + 1e-8))
        e_out_l = _fft_conv2d(e_rib_np, k_out_l_n)
        e_out_r = _fft_conv2d(e_rib_np, k_out_r_n)
        lum_fl_l = _fft_conv2d(lum_np, k_out_l_n)
        lum_fl_r = _fft_conv2d(lum_np, k_out_r_n)

        core = np.minimum(e_ctr, np.minimum(e_in_l, e_in_r))
        fl_min = np.minimum(e_out_l, e_out_r)
        fl_max = np.maximum(e_out_l, e_out_r)
        score = np.maximum(core - 1.15 * fl_min - 0.80 * fl_max, 0.0)

        is_wide_or_dark_np = (fl_max > 0.65 * core) | ((lum_15_np < 0.905 * lum_bg_np) & (np.minimum(lum_fl_l, lum_fl_r) < 0.885 * lum_bg_np) & (fl_max > 0.42 * core))
        score = np.where(is_wide_or_dark_np, 0.0, score)
        both_flanks_dark = np.maximum(lum_fl_l, lum_fl_r) < (0.89 * lum_bg_np)
        score = np.where(both_flanks_dark, score * 0.55, score)
        score = (score / (0.035 * lum_bg_np + 1.2)).astype(np.float32)

        better_np = score > best_resp_np
        best_resp_np = np.where(better_np, score, best_resp_np)
        best_ang_np = np.where(better_np, np.uint8(k), best_ang_np)

    keep_np = valid & (lum_bg_np >= 40.0) & (lum_15_np >= cfg.min_strip_lum_ratio * lum_bg_np) & (lum_crest_15_np >= cfg.min_crest_lum_ratio * lum_bg_np) & (sat_np < cfg.max_saturation)
    best_resp_np = np.where(keep_np, best_resp_np, np.float32(0.0))
    return best_resp_np, best_ang_np


def _skeletonize_mask(mask: np.ndarray) -> np.ndarray:
    """Binary 1-pixel thinning (uses `skimage.morphology.skeletonize` when installed, else vectorized Zhang-Suen)."""
    if importlib.util.find_spec("skimage") is not None:
        sk_morph = importlib.import_module("skimage.morphology")
        return np.asarray(sk_morph.skeletonize(mask), dtype=bool)

    img = np.pad(mask.astype(np.uint8), 1, mode="constant")
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]
            b_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a_trans = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (center == 1) & (b_sum >= 2) & (b_sum <= 6) & (a_trans == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (center == 1) & (b_sum >= 2) & (b_sum <= 6) & (a_trans == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                center[cond] = 0
                changed = True
    return img[1:-1, 1:-1].astype(bool)


def _connected_components_8(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of `(ys, xs)` arrays for each 8-connected True component."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    ys_all, xs_all = np.nonzero(mask)
    comps: list[tuple[np.ndarray, np.ndarray]] = []
    for r0, c0 in zip(ys_all.tolist(), xs_all.tolist(), strict=True):
        if visited[r0, c0]:
            continue
        q: collections.deque[tuple[int, int]] = collections.deque([(r0, c0)])
        visited[r0, c0] = True
        ry: list[int] = []
        rx: list[int] = []
        while q:
            r, c = q.popleft()
            ry.append(r)
            rx.append(c)
            for dr in (-1, 0, 1):
                nr = r + dr
                if nr < 0 or nr >= h:
                    continue
                for dc in (-1, 0, 1):
                    nc = c + dc
                    if 0 <= nc < w and not visited[nr, nc] and mask[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
        comps.append((np.asarray(ry, dtype=np.int32), np.asarray(rx, dtype=np.int32)))
    return comps


def _rdp_simplify(points: Sequence[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker polyline simplification in pure Python/NumPy."""
    if len(points) <= 2:
        return list(points)
    p0 = points[0]
    p1 = points[-1]
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    seg_len = math.hypot(dx, dy)
    max_d = -1.0
    idx_max = 0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        if seg_len < 1e-9:
            d = math.hypot(px - p0[0], py - p0[1])
        else:
            d = abs(dy * px - dx * py + p1[0] * p0[1] - p1[1] * p0[0]) / seg_len
        if d > max_d:
            max_d = d
            idx_max = i
    if max_d > tol:
        left = _rdp_simplify(points[: idx_max + 1], tol)
        right = _rdp_simplify(points[idx_max:], tol)
        return left[:-1] + right
    return [p0, p1]


def _polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _point_to_segment_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / l2))
    return math.hypot(pt[0] - (a[0] + t * dx), pt[1] - (a[1] + t * dy))


def _polylines_distance(poly_a: Sequence[tuple[float, float]], poly_b: Sequence[tuple[float, float]]) -> float:
    best = math.inf
    for i in range(len(poly_a) - 1):
        for j in range(len(poly_b) - 1):
            if _segments_intersect(poly_a[i], poly_a[i + 1], poly_b[j], poly_b[j + 1]) is not None:
                return 0.0
            best = min(
                best,
                _point_to_segment_dist(poly_a[i], poly_b[j], poly_b[j + 1]),
                _point_to_segment_dist(poly_a[i + 1], poly_b[j], poly_b[j + 1]),
                _point_to_segment_dist(poly_b[j], poly_a[i], poly_a[i + 1]),
                _point_to_segment_dist(poly_b[j + 1], poly_a[i], poly_a[i + 1]),
            )
    return best


def _segments_intersect(a0: tuple[float, float], a1: tuple[float, float], b0: tuple[float, float], b1: tuple[float, float]) -> tuple[float, float] | None:
    """Return intersection point `(x, y)` of closed 2D segments `a0->a1` and `b0->b1`, or None."""
    r_x, r_y = a1[0] - a0[0], a1[1] - a0[1]
    s_x, s_y = b1[0] - b0[0], b1[1] - b0[1]
    denom = r_x * s_y - r_y * s_x
    if abs(denom) < 1e-10:
        return None
    qp_x, qp_y = b0[0] - a0[0], b0[1] - a0[1]
    t = (qp_x * s_y - qp_y * s_x) / denom
    u = (qp_x * r_y - qp_y * r_x) / denom
    if -1e-6 <= t <= 1.0 + 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
        return (a0[0] + t * r_x, a0[1] + t * r_y)
    return None


def _crosses_walls(p0: tuple[float, float], p1: tuple[float, float], walls: Sequence[WallSegment2D]) -> bool:
    return any(_segments_intersect(p0, p1, w0, w1) is not None for w0, w1 in walls)


def _trace_skeleton_polylines(skel: np.ndarray, min_spur_px: int = 16, min_span_px: int = 24) -> list[list[tuple[int, int]]]:
    ys, xs = np.nonzero(skel)
    if len(xs) == 0:
        return []
    pts = set(zip(xs.tolist(), ys.tolist(), strict=True))
    nbr_offsets = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {(x, y): [(x + dx, y + dy) for dx, dy in nbr_offsets if (x + dx, y + dy) in pts] for x, y in pts}

    for _ in range(4):
        endpoints = [p for p, nbrs in adj.items() if len(nbrs) == 1]
        removed = False
        for ep in endpoints:
            if ep not in adj or len(adj[ep]) != 1:
                continue
            chain = [ep]
            curr = ep
            prev: tuple[int, int] | None = None
            while len(chain) <= min_spur_px:
                nbrs = [n for n in adj.get(curr, []) if n != prev]
                if not nbrs:
                    break
                nxt = nbrs[0]
                if len(adj.get(nxt, [])) != 2:
                    if len(adj.get(nxt, [])) >= 3:
                        for p_rem in chain:
                            for nb in list(adj.get(p_rem, [])):
                                if nb in adj and p_rem in adj[nb]:
                                    adj[nb].remove(p_rem)
                            adj.pop(p_rem, None)
                        removed = True
                    break
                chain.append(nxt)
                prev, curr = curr, nxt
        if not removed:
            break

    nodes = [p for p, nbrs in adj.items() if len(nbrs) != 2]
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    chains: list[list[tuple[int, int]]] = []

    for u in nodes:
        for v in adj.get(u, []):
            ek = (u, v) if u <= v else (v, u)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            path = [u, v]
            prev_n, curr_n = u, v
            while len(adj.get(curr_n, [])) == 2:
                n0, n1 = adj[curr_n]
                nxt_n = n1 if n0 == prev_n else n0
                ek2 = (curr_n, nxt_n) if curr_n <= nxt_n else (nxt_n, curr_n)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt_n)
                prev_n, curr_n = curr_n, nxt_n
            chains.append(path)

    chains = [ch for ch in chains if len(ch) >= max(8, min_span_px // 2)]
    merged = True
    while merged:
        merged = False
        ep_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for idx, ch in enumerate(chains):
            ep_map.setdefault(ch[0], []).append((idx, 0))
            ep_map.setdefault(ch[-1], []).append((idx, -1))
        for pt, refs in list(ep_map.items()):
            if len(refs) < 2 or len(refs) > 4:
                continue
            best_pair: tuple[int, int, int, int] | None = None
            best_cos = 0.84
            for i in range(len(refs)):
                for j in range(i + 1, len(refs)):
                    ia, ea = refs[i]
                    ib, eb = refs[j]
                    if ia == ib:
                        continue
                    ca, cb = chains[ia], chains[ib]
                    pa = ca[min(8, len(ca) - 1)] if ea == 0 else ca[max(0, len(ca) - 9)]
                    pb = cb[min(8, len(cb) - 1)] if eb == 0 else cb[max(0, len(cb) - 9)]
                    va = (pt[0] - pa[0], pt[1] - pa[1])
                    vb = (pb[0] - pt[0], pb[1] - pt[1])
                    na, nb = math.hypot(*va), math.hypot(*vb)
                    if na < 1e-3 or nb < 1e-3:
                        continue
                    c_ang = (va[0] * vb[0] + va[1] * vb[1]) / (na * nb)
                    if c_ang > best_cos:
                        best_cos = c_ang
                        best_pair = (ia, ea, ib, eb)
            if best_pair is not None:
                ia, ea, ib, eb = best_pair
                ca = list(reversed(chains[ia])) if ea == 0 else list(chains[ia])
                cb = list(chains[ib]) if eb == 0 else list(reversed(chains[ib]))
                for rm in sorted([ia, ib], reverse=True):
                    chains.pop(rm)
                chains.append(ca + cb[1:])
                merged = True
                break

    kept: list[list[tuple[int, int]]] = []
    for ch in chains:
        xs_c = [p[0] for p in ch]
        ys_c = [p[1] for p in ch]
        span = math.hypot(max(xs_c) - min(xs_c), max(ys_c) - min(ys_c))
        if len(ch) >= min_span_px or span >= min_span_px * 0.75:
            kept.append(ch)
    return kept


@attrs.define
class _MutableSegment:
    coords: list[tuple[float, float]]
    rib: float
    sem: float


def _end_leg_dir(coords: Sequence[tuple[float, float]], at_end: int) -> tuple[float, float]:
    """Outward unit tangent of the terminal straight leg (without averaging across 90-degree bends)."""
    if at_end == 0:
        p_tip = coords[0]
        p_ref = coords[1]
        dx0, dy0 = p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]
        n0 = math.hypot(dx0, dy0)
        u0 = (dx0 / n0, dy0 / n0) if n0 > 1e-6 else (1.0, 0.0)
        for k_pt in range(2, len(coords)):
            dxk, dyk = coords[k_pt - 1][0] - coords[k_pt][0], coords[k_pt - 1][1] - coords[k_pt][1]
            nk = math.hypot(dxk, dyk)
            if nk > 1e-4 and (u0[0] * (dxk / nk) + u0[1] * (dyk / nk)) >= 0.94:
                p_ref = coords[k_pt]
                if math.hypot(p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]) >= 2.0:
                    break
            else:
                break
    else:
        p_tip = coords[-1]
        p_ref = coords[-2]
        dx0, dy0 = p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]
        n0 = math.hypot(dx0, dy0)
        u0 = (dx0 / n0, dy0 / n0) if n0 > 1e-6 else (1.0, 0.0)
        for k_pt in range(len(coords) - 3, -1, -1):
            dxk, dyk = coords[k_pt + 1][0] - coords[k_pt][0], coords[k_pt + 1][1] - coords[k_pt][1]
            nk = math.hypot(dxk, dyk)
            if nk > 1e-4 and (u0[0] * (dxk / nk) + u0[1] * (dyk / nk)) >= 0.94:
                p_ref = coords[k_pt]
                if math.hypot(p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]) >= 2.0:
                    break
            else:
                break
    dx, dy = p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-6 else (1.0, 0.0)


def extract_tactile_polylines(
    rgb_ortho: np.ndarray,
    valid_floor: np.ndarray,
    *,
    x_min: float = 0.0,
    y_max: float | None = None,
    config: TactileConfig | None = None,
    wall_segments: Sequence[WallSegment2D] = (),
    semantic_scorer: SemanticPatchScorer | None = None,
    device: str | None = None,
) -> list[TactilePolyline]:
    """Extract continuous 0.30 m floor tactile guidance polylines with 4-rib Gabor quadrature and orientation-consistent graph linking."""
    cfg = config or TactileConfig()
    rgb = np.asarray(rgb_ortho, dtype=np.uint8)
    valid = np.asarray(valid_floor, dtype=bool)
    h, w, _ = rgb.shape
    res = cfg.pixel_m
    top_y = float(h * res) if y_max is None else float(y_max)

    resp_map, ang_map = compute_tactile_rib_response(rgb, valid, cfg, device=device)
    nz_vals = resp_map[resp_map > 0]
    if len(nz_vals) == 0:
        return []

    p99 = float(np.percentile(nz_vals, 99))
    hi_thr = max(0.42, min(0.62, p99 * 0.85))
    lo_thr = max(0.20, hi_thr * 0.45)
    strong = resp_map >= hi_thr
    weak = resp_map >= lo_thr

    seed_mask = _binary_close_2d(strong, 4)
    cand_mask = _binary_close_2d(weak, 9) & valid

    min_seed_px = max(12, int(round((cfg.min_seed_span_m / res) * 0.7)))
    clean_mask = np.zeros((h, w), dtype=bool)
    for ry, rx in _connected_components_8(cand_mask):
        if len(rx) < min_seed_px:
            continue
        span_m = math.hypot(int(rx.max() - rx.min()), int(ry.max() - ry.min())) * res
        if span_m < cfg.min_seed_span_m:
            continue
        if not np.any(seed_mask[ry, rx]):
            continue
        clean_mask[ry, rx] = True

    skel = _skeletonize_mask(clean_mask)
    raw_chains = _trace_skeleton_polylines(
        skel,
        min_spur_px=max(10, int(round(0.38 / res))),
        min_span_px=max(16, int(round(cfg.min_seed_span_m / res))),
    )

    ang_cos = np.array([math.cos(k * math.pi / cfg.n_angles) for k in range(cfg.n_angles)], dtype=np.float32)
    ang_sin = np.array([math.sin(k * math.pi / cfg.n_angles) for k in range(cfg.n_angles)], dtype=np.float32)

    def _world_to_px(wx: float, wy: float) -> tuple[int, int]:
        return int(round((wx - x_min) / res)), int(round((top_y - wy) / res))

    def _segment_alignment_and_score(pa: tuple[float, float], pb: tuple[float, float]) -> tuple[float, float]:
        dx_w, dy_w = pb[0] - pa[0], pb[1] - pa[1]
        length = math.hypot(dx_w, dy_w)
        if length < 1e-4:
            return 0.0, 0.0
        ux_px, uy_px = dx_w / length, -dy_w / length
        nx_px, ny_px = -uy_px, ux_px
        n_samp = max(4, int(math.ceil(length / 0.06)))
        w_sum = 0.0
        al_sum = 0.0
        r_list: list[float] = []
        for s_i in range(n_samp + 1):
            t = s_i / float(n_samp)
            c0, r0 = _world_to_px(pa[0] + t * dx_w, pa[1] + t * dy_w)
            best_r = -1.0
            best_k = 0
            for off in (-3, -1, 0, 1, 3):
                cs = int(round(c0 + nx_px * off))
                rs = int(round(r0 + ny_px * off))
                if 0 <= rs < h and 0 <= cs < w and float(resp_map[rs, cs]) > best_r:
                    best_r = float(resp_map[rs, cs])
                    best_k = int(ang_map[rs, cs])
            if best_r > 0.02:
                al = abs(ux_px * float(ang_cos[best_k]) + uy_px * float(ang_sin[best_k]))
                al_sum += best_r * al
                w_sum += best_r
                r_list.append(best_r)
        if w_sum <= 1e-6:
            return 0.0, 0.0
        return al_sum / w_sum, float(np.mean(r_list))

    # Filter and split traced polylines by tangent-to-rib orientation consistency + sharpen 90-degree corners
    oriented_polys: list[list[tuple[float, float]]] = []
    for ch in raw_chains:
        pts_w = [(x_min + (col + 0.5) * res, top_y - (row + 0.5) * res) for col, row in ch]
        simp = _rdp_simplify(pts_w, max(0.06, cfg.simplify_tol_m))
        if _polyline_length(simp) < cfg.min_seed_span_m * 0.9:
            continue
        n_sub = len(simp) - 1
        sub_ok: list[bool] = []
        sub_len: list[float] = []
        for m in range(n_sub):
            lm = math.hypot(simp[m + 1][0] - simp[m][0], simp[m + 1][1] - simp[m][1])
            al_m, _ = _segment_alignment_and_score(simp[m], simp[m + 1])
            sub_len.append(lm)
            sub_ok.append(al_m >= cfg.min_rib_alignment_cos if lm >= 0.42 else (al_m >= 0.65))
        for m in range(1, n_sub - 1):
            if sub_len[m] < 0.45 and sub_ok[m - 1] and sub_ok[m + 1]:
                sub_ok[m] = True

        cur: list[tuple[float, float]] = []
        for m in range(n_sub):
            if sub_ok[m]:
                cur = [simp[m], simp[m + 1]] if not cur else [*cur, simp[m + 1]]
            else:
                if len(cur) >= 2 and _polyline_length(cur) >= cfg.min_seed_span_m * 0.9:
                    oriented_polys.append(cur)
                cur = []
        if len(cur) >= 2 and _polyline_length(cur) >= cfg.min_seed_span_m * 0.9:
            oriented_polys.append(cur)

    segments: list[_MutableSegment] = []
    for poly in oriented_polys:
        pts_s = list(poly)
        changed_c = True
        while changed_c and len(pts_s) >= 4:
            changed_c = False
            for m in range(1, len(pts_s) - 2):
                d_bev = math.hypot(pts_s[m + 1][0] - pts_s[m][0], pts_s[m + 1][1] - pts_s[m][1])
                d_prv = math.hypot(pts_s[m][0] - pts_s[m - 1][0], pts_s[m][1] - pts_s[m - 1][1])
                d_nxt = math.hypot(pts_s[m + 2][0] - pts_s[m + 1][0], pts_s[m + 2][1] - pts_s[m + 1][1])
                if d_bev < 0.48 and d_prv >= 0.45 and d_nxt >= 0.45:
                    u1 = ((pts_s[m][0] - pts_s[m - 1][0]) / d_prv, (pts_s[m][1] - pts_s[m - 1][1]) / d_prv)
                    u2 = ((pts_s[m + 2][0] - pts_s[m + 1][0]) / d_nxt, (pts_s[m + 2][1] - pts_s[m + 1][1]) / d_nxt)
                    det = u1[0] * (-u2[1]) - u1[1] * (-u2[0])
                    if abs(u1[0] * u2[0] + u1[1] * u2[1]) <= 0.35 and abs(det) > 0.5:
                        rx_d = pts_s[m + 2][0] - pts_s[m - 1][0]
                        ry_d = pts_s[m + 2][1] - pts_s[m - 1][1]
                        t_i = (rx_d * (-u2[1]) - ry_d * (-u2[0])) / det
                        c_pt = (pts_s[m - 1][0] + t_i * u1[0], pts_s[m - 1][1] + t_i * u1[1])
                        if math.hypot(c_pt[0] - pts_s[m][0], c_pt[1] - pts_s[m][1]) < 0.65:
                            pts_s = [*pts_s[:m], c_pt, *pts_s[m + 2 :]]
                            changed_c = True
                            break

        rib_vals = [_segment_alignment_and_score(pts_s[m], pts_s[m + 1])[1] for m in range(len(pts_s) - 1)]
        mean_rib = float(np.mean(rib_vals)) if rib_vals else 0.0
        if mean_rib < lo_thr * 1.55:
            continue
        sem_p = float(semantic_scorer(rgb, pts_s)) if semantic_scorer is not None else 1.0
        if mean_rib < hi_thr * 1.10 and sem_p < cfg.min_semantic_prob:
            continue
        segments.append(_MutableSegment(coords=pts_s, rib=mean_rib, sem=sem_p))

    def _has_oriented_rib(wx: float, wy: float, ux_w: float, uy_w: float, min_r: float) -> bool:
        ux_px, uy_px = ux_w, -uy_w
        nx_w, ny_w = -uy_w, ux_w
        for off_m in (-0.12, -0.06, 0.0, 0.06, 0.12):
            cx, cy = _world_to_px(wx + nx_w * off_m, wy + ny_w * off_m)
            if 0 <= cy < h and 0 <= cx < w and valid[cy, cx] and float(resp_map[cy, cx]) >= min_r:
                k_a = int(ang_map[cy, cx])
                if abs(ux_px * float(ang_cos[k_a]) + uy_px * float(ang_sin[k_a])) >= cfg.min_rib_alignment_cos:
                    return True
        return False

    def _verify_bridge(pa: tuple[float, float], pb: tuple[float, float], la: float, lb: float) -> bool:
        dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        if dist < 0.12:
            return True
        if _crosses_walls(pa, pb, wall_segments):
            return False
        n_steps = max(4, int(math.ceil(dist / 0.14)))
        ux_w, uy_w = (pb[0] - pa[0]) / dist, (pb[1] - pa[1]) / dist
        valid_hits = 0
        rib_hits = 0
        for s_i in range(1, n_steps):
            t = s_i / float(n_steps)
            wx, wy = pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])
            c_px, r_px = _world_to_px(wx, wy)
            if not (0 <= r_px < h and 0 <= c_px < w):
                return False
            if valid[r_px, c_px]:
                valid_hits += 1
            if _has_oriented_rib(wx, wy, ux_w, uy_w, lo_thr * 0.50):
                rib_hits += 1
        denom = float(max(1, n_steps - 1))
        if valid_hits / denom < 0.90:
            return False
        if dist <= 2.20 and min(la, lb) >= 1.25:
            return True
        return (rib_hits / denom) >= 0.38

    # Collinear corridor linking with orientation-matched 4-rib Gabor verification
    bridged = True
    while bridged:
        bridged = False
        best_cand: tuple[int, int, int, int] | None = None
        best_gap = cfg.max_bridge_gap_m
        for i in range(len(segments)):
            ca = segments[i].coords
            la = _polyline_length(ca)
            for j in range(i + 1, len(segments)):
                cb = segments[j].coords
                lb = _polyline_length(cb)
                for ea in (0, -1):
                    pa = ca[ea]
                    ua = _end_leg_dir(ca, ea)
                    for eb in (0, -1):
                        pb = cb[eb]
                        ub_out = _end_leg_dir(cb, eb)
                        ub = (-ub_out[0], -ub_out[1])
                        gv = (pb[0] - pa[0], pb[1] - pa[1])
                        gd = math.hypot(*gv)
                        min_cos = 0.962 if gd <= 2.50 else 0.985
                        if gd >= best_gap or (ua[0] * ub[0] + ua[1] * ub[1]) < min_cos:
                            continue
                        if gd > 0.14:
                            ug = (gv[0] / gd, gv[1] / gd)
                            if (ua[0] * ug[0] + ua[1] * ug[1]) < min_cos or (ub[0] * ug[0] + ub[1] * ug[1]) < min_cos:
                                continue
                            lat = max(abs(-ua[1] * gv[0] + ua[0] * gv[1]), abs(-ub[1] * gv[0] + ub[0] * gv[1]))
                            if lat > min(0.28, 0.14 + 0.010 * gd):
                                continue
                            if not _verify_bridge(pa, pb, la, lb):
                                continue
                        best_gap = gd
                        best_cand = (i, j, ea, eb)
        if best_cand is not None:
            i, j, ea, eb = best_cand
            ca = segments[i].coords
            cb = segments[j].coords
            seq_a = list(reversed(ca)) if ea == 0 else ca
            seq_b = cb if eb == 0 else list(reversed(cb))
            merged_c = _rdp_simplify(seq_a + seq_b, cfg.simplify_tol_m)
            la, lb = _polyline_length(ca), _polyline_length(cb)
            wt = max(1e-6, la + lb)
            rib_m = (la * segments[i].rib + lb * segments[j].rib) / wt
            sem_m = (la * segments[i].sem + lb * segments[j].sem) / wt
            segments.pop(j)
            segments.pop(i)
            segments.append(_MutableSegment(coords=merged_c, rib=rib_m, sem=sem_m))
            bridged = True

    # Prune short dead-end fragments before L/T-junction corner snapping
    seg_lens = [_polyline_length(s.coords) for s in segments]
    kept_pre: list[_MutableSegment] = []
    for idx_s, seg_s in enumerate(segments):
        if seg_lens[idx_s] >= cfg.min_spine_length_m:
            kept_pre.append(seg_s)
            continue
        p0_s = seg_s.coords[0]
        p1_s = seg_s.coords[-1]
        near_0 = {k for k in range(len(segments)) if k != idx_s and seg_lens[k] >= cfg.min_spine_length_m and _polylines_distance([p0_s, p0_s], segments[k].coords) <= 1.20}
        near_1 = {k for k in range(len(segments)) if k != idx_s and seg_lens[k] >= cfg.min_spine_length_m and _polylines_distance([p1_s, p1_s], segments[k].coords) <= 1.20}
        if near_0 and near_1 and len(near_0 | near_1) >= 2:
            kept_pre.append(seg_s)
    segments = kept_pre

    # 90-deg L/T-junction corner closure
    for i, seg in enumerate(segments):
        coords = list(seg.coords)
        for end_idx in (0, -1):
            p_tip = coords[end_idx]
            u_out = _end_leg_dir(coords, end_idx)
            ray_end = (p_tip[0] + u_out[0] * cfg.junction_snap_m, p_tip[1] + u_out[1] * cfg.junction_snap_m)
            best_hit: tuple[float, float] | None = None
            best_d = cfg.junction_snap_m
            for j, other in enumerate(segments):
                if i == j:
                    continue
                oc = other.coords
                uo0, uo1 = _end_leg_dir(oc, 0), _end_leg_dir(oc, -1)
                ext_oc = [(oc[0][0] + uo0[0] * 1.6, oc[0][1] + uo0[1] * 1.6), *oc, (oc[-1][0] + uo1[0] * 1.6, oc[-1][1] + uo1[1] * 1.6)]
                for k_s in range(len(ext_oc) - 1):
                    sub_dx = ext_oc[k_s + 1][0] - ext_oc[k_s][0]
                    sub_dy = ext_oc[k_s + 1][1] - ext_oc[k_s][1]
                    sub_l = math.hypot(sub_dx, sub_dy)
                    if sub_l <= 1e-4 or abs(u_out[0] * (sub_dx / sub_l) + u_out[1] * (sub_dy / sub_l)) > 0.35:
                        continue
                    hit = _segments_intersect(p_tip, ray_end, ext_oc[k_s], ext_oc[k_s + 1])
                    if hit is None:
                        continue
                    dh = math.hypot(hit[0] - p_tip[0], hit[1] - p_tip[1])
                    if 0.04 < dh < best_d and not _crosses_walls(p_tip, hit, wall_segments):
                        c_px, r_px = _world_to_px(hit[0], hit[1])
                        if 0 <= r_px < h and 0 <= c_px < w and valid[r_px, c_px]:
                            best_d = dh
                            best_hit = hit
            if best_hit is not None:
                if end_idx == 0:
                    coords.insert(0, best_hit)
                else:
                    coords.append(best_hit)
        seg.coords = _rdp_simplify(coords, cfg.simplify_tol_m)

    # Connected 1D corridor guidance backbone pruning
    n_seg = len(segments)
    comp_id = [-1] * n_seg
    backbone: list[_MutableSegment] = []
    cid = 0
    for i in range(n_seg):
        if comp_id[i] != -1:
            continue
        queue = [i]
        comp_id[i] = cid
        members = [i]
        while queue:
            u_idx = queue.pop()
            for v_idx in range(n_seg):
                if comp_id[v_idx] == -1 and _polylines_distance(segments[u_idx].coords, segments[v_idx].coords) <= 0.70:
                    comp_id[v_idx] = cid
                    queue.append(v_idx)
                    members.append(v_idx)
        cid += 1
        comp_len = sum(_polyline_length(segments[m].coords) for m in members)
        all_x = [p[0] for m in members for p in segments[m].coords]
        all_y = [p[1] for m in members for p in segments[m].coords]
        comp_span = math.hypot(max(all_x) - min(all_x), max(all_y) - min(all_y)) if all_x else 0.0
        if comp_len >= cfg.min_backbone_length_m or comp_span >= cfg.min_backbone_length_m * 0.9:
            for m in members:
                backbone.append(segments[m])

    backbone.sort(key=lambda s: (min(p[1] for p in s.coords), min(p[0] for p in s.coords)))
    out: list[TactilePolyline] = []
    for idx, seg in enumerate(backbone, start=1):
        pts_final = [(round(float(x), 3), round(float(y), 3)) for x, y in seg.coords]
        if len(pts_final) < 2:
            continue
        out.append(
            TactilePolyline(
                name=f"tactile_guidance_{idx:03d}",
                path=pts_final,
                width=round(cfg.strip_width_m, 3),
                kind="guidance",
                length_m=round(_polyline_length(pts_final), 3),
                mean_rib_score=round(seg.rib, 4),
                semantic_prob=round(seg.sem, 4),
            )
        )
    return out
