"""Median-depth, RGB, and transmittance-attributed Gaussian splatting in deterministic PyTorch (with NumPy CPU fallback)."""

from __future__ import annotations

import importlib.util
import math
from typing import TYPE_CHECKING

import attrs
import numpy as np

from arena_assets.impl.collider_gen.cameras import NEAR, Camera
from arena_assets.impl.collider_gen.gaussians import GaussianSet

if TYPE_CHECKING:
    import torch

BLUR = 0.3
"""Square pixels added to every footprint's covariance."""
MIN_ALPHA = 1 / 255
MAX_ALPHA = 0.999
CHUNK = 1 << 23
"""Candidate pixels per batch of Gaussians, bounds memory."""
FIXED_POINT = 1 << 24
"""Absorption is summed as integers, so the sum is exact and deterministic on the GPU."""


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


@attrs.frozen
class View:
    camera: Camera
    median: np.ndarray
    """Depth in meters along the forward axis where half the light is blocked, 0 = never half."""


@attrs.frozen
class RgbDepthIdView:
    camera: Camera
    rgb: np.ndarray
    """H x W x 3 float32 in [0, 1], front-to-back transmittance composited."""
    median: np.ndarray
    """H x W float32 median depth in meters (0 = <50% light blocked)."""
    alpha: np.ndarray
    """H x W float32 total accumulated opacity in [0, 1]."""
    top_gaussian_id: np.ndarray
    """H x W int64 index into original GaussianSet (or -1 where empty) with max transmittance*alpha."""


@attrs.frozen
class _Splats:
    """The Gaussians in front of one camera, near to far, as footprints on its image."""

    depth: torch.Tensor
    center: torch.Tensor
    conic: torch.Tensor
    opacity: torch.Tensor
    first: torch.Tensor
    extent: torch.Tensor
    global_id: torch.Tensor
    rgb: torch.Tensor | None = None


def device() -> torch.device:
    """The GPU when torch sees one, else the CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GpuGaussianScene:
    """Resident GPU (or CPU fallback) representation of a GaussianSet for multi-camera RGB+Depth+ID rendering and 2D->3D mask lifting."""

    def __init__(self, gaussians: GaussianSet, dev: torch.device | None = None) -> None:
        self._use_torch = _has_torch()
        raw_rgb = gaussians.rgbs if gaussians.rgbs is not None else np.full((len(gaussians), 3), 0.5, dtype=np.float32)
        if self._use_torch:
            import torch

            self.device: torch.device | None = dev or device()
            self.means = torch.as_tensor(gaussians.means, dtype=torch.float32, device=self.device)
            self.covariances = torch.as_tensor(gaussians.covariances, dtype=torch.float32, device=self.device)
            self.opacities = torch.as_tensor(gaussians.opacities, dtype=torch.float32, device=self.device)
            self.rgbs = torch.as_tensor(raw_rgb, dtype=torch.float32, device=self.device)
        else:
            self.device = None
            self._means_np = np.asarray(gaussians.means, dtype=np.float32)
            self._covs_np = np.asarray(gaussians.covariances, dtype=np.float32)
            self._opac_np = np.asarray(gaussians.opacities, dtype=np.float32)
            self._rgbs_np = np.asarray(raw_rgb, dtype=np.float32)

    def __len__(self) -> int:
        if self._use_torch:
            return int(self.means.shape[0])
        return int(self._means_np.shape[0])

    def render_rgbd_id(
        self,
        camera: Camera,
        *,
        max_depth: float = 45.0,
        bg_rgb: tuple[float, float, float] = (0.08, 0.09, 0.11),
    ) -> RgbDepthIdView:
        if not self._use_torch:
            rgb_np, med_np, alpha_np, top_np, _ = _splat_camera_numpy(
                self._means_np,
                self._covs_np,
                self._opac_np,
                self._rgbs_np,
                camera,
                max_depth=max_depth,
                bg_rgb=bg_rgb,
                need_lift_buffers=False,
            )
            return RgbDepthIdView(camera=camera, rgb=rgb_np, median=med_np, alpha=alpha_np, top_gaussian_id=top_np)

        rgb_t, med_t, alpha_t, top_id_t, _ = self._splat_camera(camera, max_depth=max_depth, bg_rgb=bg_rgb, need_lift_buffers=False)
        return RgbDepthIdView(
            camera=camera,
            rgb=rgb_t.cpu().numpy(),
            median=med_t.cpu().numpy(),
            alpha=alpha_t.cpu().numpy(),
            top_gaussian_id=top_id_t.cpu().numpy(),
        )

    def lift_2d_masks(
        self,
        camera: Camera,
        instance_masks: np.ndarray,
        *,
        max_depth: float = 35.0,
        min_weight: float = 0.02,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Back-project M binary/soft 2D masks (M x H x W) onto all N 3D Gaussians via exact transmittance weights w_{p,g} = T_{p,g} * alpha_{p,g}."""
        import torch

        assert self.device is not None
        m_count = int(instance_masks.shape[0])
        n_tot = len(self)
        if m_count == 0:
            return torch.zeros((n_tot, 0), dtype=torch.float32, device=self.device), torch.zeros(n_tot, dtype=torch.float32, device=self.device)

        _, _, _, _, buf = self._splat_camera(camera, max_depth=max_depth, bg_rgb=(0.0, 0.0, 0.0), need_lift_buffers=True)
        assert buf is not None
        pix, gid, weight = buf
        keep = weight >= min_weight
        pix, gid, weight = pix[keep], gid[keep], weight[keep]

        vis = torch.zeros(n_tot, dtype=torch.float32, device=self.device)
        vis.scatter_add_(0, gid, weight)

        masks_flat = torch.as_tensor(instance_masks.reshape(m_count, -1), dtype=torch.float32, device=self.device)
        scores = torch.zeros((n_tot, m_count), dtype=torch.float32, device=self.device)
        step = 2_000_000
        for s in range(0, len(pix), step):
            p_c = pix[s : s + step]
            g_c = gid[s : s + step]
            w_c = weight[s : s + step]
            m_vals = masks_flat[:, p_c].T * w_c[:, None]
            scores.scatter_add_(0, g_c[:, None].expand(-1, m_count), m_vals)
        return scores, vis

    def lift_2d_masks_np(
        self,
        camera: Camera,
        instance_masks: np.ndarray,
        *,
        max_depth: float = 35.0,
        min_weight: float = 0.02,
    ) -> tuple[np.ndarray, np.ndarray]:
        """NumPy-returning wrapper around `lift_2d_masks` that runs on PyTorch when available or pure NumPy otherwise."""
        if self._use_torch:
            scores_t, vis_t = self.lift_2d_masks(camera, instance_masks, max_depth=max_depth, min_weight=min_weight)
            return scores_t.cpu().numpy(), vis_t.cpu().numpy()

        m_count = int(instance_masks.shape[0])
        n_tot = len(self)
        if m_count == 0:
            return np.zeros((n_tot, 0), dtype=np.float32), np.zeros(n_tot, dtype=np.float32)

        _, _, _, _, buf = _splat_camera_numpy(
            self._means_np,
            self._covs_np,
            self._opac_np,
            self._rgbs_np,
            camera,
            max_depth=max_depth,
            bg_rgb=(0.0, 0.0, 0.0),
            need_lift_buffers=True,
        )
        assert buf is not None
        pix, gid, weight = buf
        keep = weight >= min_weight
        pix, gid, weight = pix[keep], gid[keep], weight[keep]

        vis = np.zeros(n_tot, dtype=np.float32)
        np.add.at(vis, gid, weight)

        masks_flat = np.asarray(instance_masks, dtype=np.float32).reshape(m_count, -1)
        scores = np.zeros((n_tot, m_count), dtype=np.float32)
        if len(pix) > 0:
            m_vals = masks_flat[:, pix].T * weight[:, None]
            np.add.at(scores, gid, m_vals)
        return scores, vis

    def render_ortho_tile(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        *,
        pixel_m: float = 0.02,
        bg_rgb: tuple[float, float, float] = (0.07, 0.08, 0.10),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render top-down (-Z) orthographic RGB + alpha tile over [x0, x1] x [y0, y1] at `pixel_m` meters/pixel."""
        if self._use_torch:
            return render_ortho_tile_rgb(self.means, self.covariances, self.opacities, self.rgbs, x0, x1, y0, y1, pixel_m=pixel_m, bg_rgb=bg_rgb)
        return _render_ortho_tile_numpy(self._means_np, self._covs_np, self._opac_np, self._rgbs_np, x0, x1, y0, y1, pixel_m=pixel_m, bg_rgb=bg_rgb)

    def _splat_camera(
        self,
        camera: Camera,
        *,
        max_depth: float,
        bg_rgb: tuple[float, float, float],
        need_lift_buffers: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        import torch

        assert self.device is not None
        size = camera.size
        splats = _project(self.means, self.covariances, self.opacities, camera, rgbs=self.rgbs, max_depth=max_depth)
        bg = torch.tensor(bg_rgb, dtype=torch.float32, device=self.device)
        if len(splats.depth) == 0:
            empty_rgb = bg.view(1, 1, 3).expand(size, size, 3).clone()
            z = torch.zeros((size, size), dtype=torch.float32, device=self.device)
            neg = torch.full((size, size), -1, dtype=torch.int64, device=self.device)
            buf = (z.long().view(-1)[:0], z.long().view(-1)[:0], z.view(-1)[:0]) if need_lift_buffers else None
            return empty_rgb, z, z.clone(), neg, buf

        pixel, depth, absorption, alpha_f, frag_idx = _fragments_extended(splats, size)
        if len(pixel) == 0:
            empty_rgb = bg.view(1, 1, 3).expand(size, size, 3).clone()
            z = torch.zeros((size, size), dtype=torch.float32, device=self.device)
            neg = torch.full((size, size), -1, dtype=torch.int64, device=self.device)
            buf = (pixel, pixel, depth) if need_lift_buffers else None
            return empty_rgb, z, z.clone(), neg, buf

        pixel, order = torch.sort(pixel, stable=True)
        depth = depth[order]
        absorption = absorption[order]
        alpha_f = alpha_f[order]
        frag_idx = frag_idx[order]

        starts = torch.ones_like(pixel, dtype=torch.bool)
        starts[1:] = pixel[1:] != pixel[:-1]
        total = torch.cumsum(absorption, 0)
        start_of = torch.cummax(torch.where(starts, torch.arange(len(pixel), device=self.device), 0), 0).values
        cum_inclusive = total - total[start_of] + absorption[start_of]
        cum_before = cum_inclusive - absorption

        median = torch.zeros(size * size, dtype=depth.dtype, device=self.device)
        blocked = cum_inclusive >= round(math.log(2) * FIXED_POINT)
        crossing = blocked & (starts | ~torch.roll(blocked, 1))
        median[pixel[crossing]] = depth[crossing]

        trans_before = torch.exp(-(cum_before.to(torch.float32) / float(FIXED_POINT)))
        weight = trans_before * alpha_f

        assert splats.rgb is not None
        frag_rgb = splats.rgb[frag_idx] * weight[:, None]
        rgb_flat = torch.zeros((size * size, 3), dtype=torch.float32, device=self.device)
        rgb_flat.scatter_add_(0, pixel[:, None].expand(-1, 3), frag_rgb)

        alpha_flat = torch.zeros(size * size, dtype=torch.float32, device=self.device)
        alpha_flat.scatter_add_(0, pixel, weight)
        alpha_flat = alpha_flat.clamp(0.0, 1.0)
        rgb_flat = (rgb_flat + (1.0 - alpha_flat[:, None]) * bg[None, :]).clamp(0.0, 1.0)

        gid = splats.global_id[frag_idx]
        w_quant = torch.clamp((weight * 1_000_000.0).long(), min=0, max=(1 << 30) - 1)
        packed = (w_quant << 32) | (gid & 0xFFFFFFFF)
        max_packed = torch.full((size * size,), -1, dtype=torch.int64, device=self.device)
        max_packed.scatter_reduce_(0, pixel, packed, reduce="amax", include_self=True)
        top_id = torch.where(max_packed >= 0, max_packed & 0xFFFFFFFF, torch.full_like(max_packed, -1))

        lift_buf = (pixel, gid, weight) if need_lift_buffers else None
        return (
            rgb_flat.reshape(size, size, 3),
            median.reshape(size, size),
            alpha_flat.reshape(size, size),
            top_id.reshape(size, size),
            lift_buf,
        )


def _splat_camera_numpy(
    means: np.ndarray,
    covariances: np.ndarray,
    opacities: np.ndarray,
    rgbs: np.ndarray,
    camera: Camera,
    *,
    max_depth: float,
    bg_rgb: tuple[float, float, float],
    need_lift_buffers: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Deterministic vectorized NumPy camera splatting matching the PyTorch pipeline when `torch` is absent."""
    size = camera.size
    bg = np.asarray(bg_rgb, dtype=np.float32)
    rot = np.asarray(camera.rotation, dtype=np.float32)
    local = (means - np.asarray(camera.position, dtype=np.float32)) @ rot.T
    focal, middle = float(camera.focal), size / 2.0
    fov_guard = 1.45 * middle / focal

    keep = (local[:, 2] > NEAR) & (opacities >= MIN_ALPHA)
    if math.isfinite(max_depth):
        keep = keep & (local[:, 2] <= max_depth) & (np.abs(local[:, 0]) <= fov_guard * local[:, 2]) & (np.abs(local[:, 1]) <= fov_guard * local[:, 2])

    empty_rgb = np.broadcast_to(bg.reshape(1, 1, 3), (size, size, 3)).copy()
    empty_z = np.zeros((size, size), dtype=np.float32)
    empty_id = np.full((size, size), -1, dtype=np.int64)
    empty_buf = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)) if need_lift_buffers else None

    global_ids = np.flatnonzero(keep).astype(np.int64)
    if len(global_ids) == 0:
        return empty_rgb, empty_z, empty_z.copy(), empty_id, empty_buf

    local = local[keep]
    opac_sub = opacities[keep]
    rgb_sub = rgbs[keep]
    cov_sub = rot[None, :, :] @ covariances[keep] @ rot.T[None, :, :]

    order = np.argsort(local[:, 2], kind="mergesort")
    local, cov_sub, opac_sub, rgb_sub, global_ids = local[order], cov_sub[order], opac_sub[order], rgb_sub[order], global_ids[order]

    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    limit = 1.3 * middle / focal
    jac = np.zeros((len(z), 2, 3), dtype=np.float32)
    jac[:, 0, 0] = jac[:, 1, 1] = focal / z
    jac[:, 0, 2] = -focal * np.clip(x / z, -limit, limit) / z
    jac[:, 1, 2] = -focal * np.clip(y / z, -limit, limit) / z
    fp = jac @ cov_sub @ np.swapaxes(jac, 1, 2) + BLUR * np.eye(2, dtype=np.float32)[None, :, :]
    xx, xy, yy = fp[:, 0, 0], fp[:, 0, 1], fp[:, 1, 1]
    center = np.stack([focal * x / z + middle, focal * y / z + middle], axis=1)

    det = np.maximum(xx * yy - xy * xy, 1e-9)
    conic = np.stack([yy, -xy, xx], axis=1) / det[:, None]
    reach = np.sqrt(2.0 * np.log(np.maximum(opac_sub / MIN_ALPHA, 1.0001)))[:, None] * np.sqrt(np.maximum(np.stack([xx, yy], axis=1), 0.0))
    reach = np.minimum(reach, float(size))
    first = np.clip(np.ceil(center - reach - 0.5), 0, size).astype(np.int64)
    last = np.clip(np.floor(center + reach - 0.5), -1, size - 1).astype(np.int64)
    extent = np.maximum(last - first + 1, 0)

    counts = extent[:, 0] * extent[:, 1]
    if int(counts.sum()) == 0:
        return empty_rgb, empty_z, empty_z.copy(), empty_id, empty_buf

    ends = np.cumsum(counts)
    begins = ends - counts
    index = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    offset = np.arange(len(index), dtype=np.int64) - begins[index]
    col = first[index, 0] + offset % extent[index, 0]
    row = first[index, 1] + offset // extent[index, 0]
    dx = center[index, 0] - col - 0.5
    dy = center[index, 1] - row - 0.5
    c_i = conic[index]
    falloff = 0.5 * (c_i[:, 0] * dx * dx + c_i[:, 2] * dy * dy) + c_i[:, 1] * dx * dy
    alpha = np.minimum(opac_sub[index] * np.exp(-np.clip(falloff, 0.0, 20.0)), MAX_ALPHA)
    hit = (falloff >= 0.0) & (alpha >= MIN_ALPHA)
    if not np.any(hit):
        return empty_rgb, empty_z, empty_z.copy(), empty_id, empty_buf

    pixel = (row * size + col)[hit]
    depth = z[index[hit]]
    alpha_f = alpha[hit].astype(np.float32)
    absorption = np.rint(-np.log1p(-alpha_f.astype(np.float64)) * FIXED_POINT).astype(np.int64)
    frag_idx = index[hit]

    s_ord = np.argsort(pixel, kind="mergesort")
    pixel, depth, absorption, alpha_f, frag_idx = pixel[s_ord], depth[s_ord], absorption[s_ord], alpha_f[s_ord], frag_idx[s_ord]

    starts = np.ones(len(pixel), dtype=bool)
    starts[1:] = pixel[1:] != pixel[:-1]
    total = np.cumsum(absorption)
    start_of = np.maximum.accumulate(np.where(starts, np.arange(len(pixel), dtype=np.int64), 0))
    cum_inc = total - total[start_of] + absorption[start_of]
    cum_before = cum_inc - absorption

    median = np.zeros(size * size, dtype=np.float32)
    blocked = cum_inc >= round(math.log(2) * FIXED_POINT)
    prev_blocked = np.empty_like(blocked)
    prev_blocked[0] = False
    prev_blocked[1:] = blocked[:-1]
    crossing = blocked & (starts | ~prev_blocked)
    median[pixel[crossing]] = depth[crossing]

    weight = (np.exp(-(cum_before.astype(np.float32) / float(FIXED_POINT))) * alpha_f).astype(np.float32)

    rgb_flat = np.zeros((size * size, 3), dtype=np.float32)
    np.add.at(rgb_flat, pixel, rgb_sub[frag_idx] * weight[:, None])
    alpha_flat = np.zeros(size * size, dtype=np.float32)
    np.add.at(alpha_flat, pixel, weight)
    alpha_flat = np.clip(alpha_flat, 0.0, 1.0)
    rgb_flat = np.clip(rgb_flat + (1.0 - alpha_flat[:, None]) * bg[None, :], 0.0, 1.0)

    gid = global_ids[frag_idx]
    w_quant = np.clip((weight * 1_000_000.0).astype(np.int64), 0, (1 << 30) - 1)
    packed = (w_quant << 32) | (gid & 0xFFFFFFFF)
    max_packed = np.full(size * size, -1, dtype=np.int64)
    np.maximum.at(max_packed, pixel, packed)
    top_id = np.where(max_packed >= 0, max_packed & 0xFFFFFFFF, -1)

    lift_buf = (pixel, gid, weight) if need_lift_buffers else None
    return (
        rgb_flat.reshape(size, size, 3),
        median.reshape(size, size),
        alpha_flat.reshape(size, size),
        top_id.reshape(size, size),
        lift_buf,
    )


def _render_ortho_tile_numpy(
    means: np.ndarray,
    covariances: np.ndarray,
    opacities: np.ndarray,
    rgbs: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    pixel_m: float = 0.02,
    bg_rgb: tuple[float, float, float] = (0.07, 0.08, 0.10),
) -> tuple[np.ndarray, np.ndarray]:
    w_px = max(1, int(round((x1 - x0) / pixel_m)))
    h_px = max(1, int(round((y1 - y0) / pixel_m)))
    pad_m = 1.0
    bg = np.asarray(bg_rgb, dtype=np.float32)
    keep = (means[:, 0] >= x0 - pad_m) & (means[:, 0] <= x1 + pad_m) & (means[:, 1] >= y0 - pad_m) & (means[:, 1] <= y1 + pad_m) & (opacities >= MIN_ALPHA)
    empty_rgb = np.broadcast_to(bg.reshape(1, 1, 3), (h_px, w_px, 3)).copy()
    if not np.any(keep):
        return empty_rgb, np.zeros((h_px, w_px), dtype=np.float32)

    m_sub = means[keep]
    c_sub = covariances[keep]
    o_sub = opacities[keep]
    r_sub = rgbs[keep]
    order = np.argsort(-m_sub[:, 2], kind="mergesort")
    m_sub, c_sub, o_sub, r_sub = m_sub[order], c_sub[order], o_sub[order], r_sub[order]

    inv_pm2 = 1.0 / (pixel_m * pixel_m)
    xx = c_sub[:, 0, 0] * inv_pm2 + BLUR
    xy = -c_sub[:, 0, 1] * inv_pm2
    yy = c_sub[:, 1, 1] * inv_pm2 + BLUR
    cx = (m_sub[:, 0] - x0) / pixel_m
    cy = (y1 - m_sub[:, 1]) / pixel_m
    center = np.stack([cx, cy], axis=1)

    det = np.maximum(xx * yy - xy * xy, 1e-9)
    conic = np.stack([yy, -xy, xx], axis=1) / det[:, None]
    reach = np.sqrt(2.0 * np.log(np.maximum(o_sub / MIN_ALPHA, 1.0001)))[:, None] * np.sqrt(np.maximum(np.stack([xx, yy], axis=1), 0.0))
    reach = np.minimum(reach, 96.0)

    first_x = np.clip(np.ceil(cx - reach[:, 0] - 0.5), 0, w_px).astype(np.int64)
    first_y = np.clip(np.ceil(cy - reach[:, 1] - 0.5), 0, h_px).astype(np.int64)
    last_x = np.clip(np.floor(cx + reach[:, 0] - 0.5), -1, w_px - 1).astype(np.int64)
    last_y = np.clip(np.floor(cy + reach[:, 1] - 0.5), -1, h_px - 1).astype(np.int64)
    ext_x = np.maximum(last_x - first_x + 1, 0)
    ext_y = np.maximum(last_y - first_y + 1, 0)

    counts = ext_x * ext_y
    if int(counts.sum()) == 0:
        return empty_rgb, np.zeros((h_px, w_px), dtype=np.float32)

    ends = np.cumsum(counts)
    begins = ends - counts
    index = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    offset = np.arange(len(index), dtype=np.int64) - begins[index]
    col = first_x[index] + offset % ext_x[index]
    row = first_y[index] + offset // ext_x[index]
    dx = center[index, 0] - col - 0.5
    dy = center[index, 1] - row - 0.5
    ci = conic[index]
    falloff = 0.5 * (ci[:, 0] * dx * dx + ci[:, 2] * dy * dy) + ci[:, 1] * dx * dy
    alpha = np.minimum(o_sub[index] * np.exp(-np.clip(falloff, 0.0, 20.0)), MAX_ALPHA)
    hit = (falloff >= 0.0) & (alpha >= MIN_ALPHA)
    if not np.any(hit):
        return empty_rgb, np.zeros((h_px, w_px), dtype=np.float32)

    pixel = (row * w_px + col)[hit]
    alpha_f = alpha[hit].astype(np.float32)
    absorption = np.rint(-np.log1p(-alpha_f.astype(np.float64)) * FIXED_POINT).astype(np.int64)
    frag_idx = index[hit]

    s_ord = np.argsort(pixel, kind="mergesort")
    pixel, absorption, alpha_f, frag_idx = pixel[s_ord], absorption[s_ord], alpha_f[s_ord], frag_idx[s_ord]
    starts = np.ones(len(pixel), dtype=bool)
    starts[1:] = pixel[1:] != pixel[:-1]
    total = np.cumsum(absorption)
    start_of = np.maximum.accumulate(np.where(starts, np.arange(len(pixel), dtype=np.int64), 0))
    cum_before = total - total[start_of] + absorption[start_of] - absorption
    weight = (np.exp(-(cum_before.astype(np.float32) / float(FIXED_POINT))) * alpha_f).astype(np.float32)

    rgb_flat = np.zeros((h_px * w_px, 3), dtype=np.float32)
    np.add.at(rgb_flat, pixel, r_sub[frag_idx] * weight[:, None])
    alpha_flat = np.zeros(h_px * w_px, dtype=np.float32)
    np.add.at(alpha_flat, pixel, weight)
    alpha_flat = np.clip(alpha_flat, 0.0, 1.0)
    rgb_flat = np.clip(rgb_flat + (1.0 - alpha_flat[:, None]) * bg[None, :], 0.0, 1.0)
    return rgb_flat.reshape(h_px, w_px, 3), alpha_flat.reshape(h_px, w_px)


def render_ortho_tile_rgb(
    means: torch.Tensor | np.ndarray,
    covariances: torch.Tensor | np.ndarray,
    opacities: torch.Tensor | np.ndarray,
    rgbs: torch.Tensor | np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    pixel_m: float = 0.02,
    bg_rgb: tuple[float, float, float] = (0.07, 0.08, 0.10),
) -> tuple[np.ndarray, np.ndarray]:
    """Render an exact top-down (-Z) orthographic RGB + alpha tile over [x0, x1] x [y0, y1] at `pixel_m` meters/pixel.

    Image convention: row 0 = y1 (north at top), row H-1 = y0 (south at bottom); col 0 = x0 (west), col W-1 = x1 (east).
    """
    if isinstance(means, np.ndarray) or not _has_torch():
        return _render_ortho_tile_numpy(
            np.asarray(means, dtype=np.float32),
            np.asarray(covariances, dtype=np.float32),
            np.asarray(opacities, dtype=np.float32),
            np.asarray(rgbs, dtype=np.float32),
            x0,
            x1,
            y0,
            y1,
            pixel_m=pixel_m,
            bg_rgb=bg_rgb,
        )

    import torch

    assert isinstance(means, torch.Tensor)
    assert isinstance(covariances, torch.Tensor)
    assert isinstance(opacities, torch.Tensor)
    assert isinstance(rgbs, torch.Tensor)

    dev = means.device
    w_px = max(1, int(round((x1 - x0) / pixel_m)))
    h_px = max(1, int(round((y1 - y0) / pixel_m)))
    pad_m = 1.0
    keep = (means[:, 0] >= x0 - pad_m) & (means[:, 0] <= x1 + pad_m) & (means[:, 1] >= y0 - pad_m) & (means[:, 1] <= y1 + pad_m) & (opacities >= MIN_ALPHA)
    bg = torch.tensor(bg_rgb, dtype=torch.float32, device=dev)
    if not bool(keep.any()):
        empty = bg.view(1, 1, 3).expand(h_px, w_px, 3).cpu().numpy()
        return empty, np.zeros((h_px, w_px), dtype=np.float32)

    m_sub = means[keep]
    c_sub = covariances[keep]
    o_sub = opacities[keep]
    r_sub = rgbs[keep]
    order = torch.argsort(-m_sub[:, 2], stable=True)
    m_sub, c_sub, o_sub, r_sub = m_sub[order], c_sub[order], o_sub[order], r_sub[order]

    inv_pm2 = 1.0 / (pixel_m * pixel_m)
    xx = c_sub[:, 0, 0] * inv_pm2 + BLUR
    xy = -c_sub[:, 0, 1] * inv_pm2
    yy = c_sub[:, 1, 1] * inv_pm2 + BLUR
    cx = (m_sub[:, 0] - x0) / pixel_m
    cy = (y1 - m_sub[:, 1]) / pixel_m
    center = torch.stack([cx, cy], 1)

    det = (xx * yy - xy * xy).clamp(min=1e-9)
    conic = torch.stack([yy, -xy, xx], 1) / det[:, None]
    reach = torch.sqrt(2 * torch.log((o_sub / MIN_ALPHA).clamp(min=1.0001)))[:, None] * torch.sqrt(torch.stack([xx, yy], 1).clamp(min=0.0))
    reach = reach.clamp(max=96.0)

    first_x = torch.ceil(cx - reach[:, 0] - 0.5).clamp(min=0, max=w_px).long()
    first_y = torch.ceil(cy - reach[:, 1] - 0.5).clamp(min=0, max=h_px).long()
    last_x = torch.floor(cx + reach[:, 0] - 0.5).clamp(min=-1, max=w_px - 1).long()
    last_y = torch.floor(cy + reach[:, 1] - 0.5).clamp(min=-1, max=h_px - 1).long()
    ext_x = (last_x - first_x + 1).clamp(min=0)
    ext_y = (last_y - first_y + 1).clamp(min=0)

    count = ext_x * ext_y
    ends = torch.cumsum(count, 0)
    begins = ends - count
    pixels_l, abs_l, alpha_l, idx_l = [], [], [], []
    start = 0
    while start < len(count):
        stop = max(start + 1, int(torch.searchsorted(ends, begins[start] + CHUNK, right=True)))
        index = torch.repeat_interleave(torch.arange(start, stop, device=dev), count[start:stop])
        offset = torch.arange(len(index), device=dev) + begins[start] - begins[index]
        col = first_x[index] + offset % ext_x[index]
        row = first_y[index] + offset // ext_x[index]
        dx = center[index, 0] - col - 0.5
        dy = center[index, 1] - row - 0.5
        ci = conic[index]
        falloff = 0.5 * (ci[:, 0] * dx * dx + ci[:, 2] * dy * dy) + ci[:, 1] * dx * dy
        alpha = (o_sub[index] * torch.exp(-falloff.clamp(min=0.0, max=20.0))).clamp(max=MAX_ALPHA)
        hit = (falloff >= 0) & (alpha >= MIN_ALPHA)
        pixels_l.append((row * w_px + col)[hit])
        abs_l.append(torch.round(-torch.log1p(-alpha[hit]).double() * FIXED_POINT).long())
        alpha_l.append(alpha[hit])
        idx_l.append(index[hit])
        start = stop

    if not pixels_l:
        empty = bg.view(1, 1, 3).expand(h_px, w_px, 3).cpu().numpy()
        return empty, np.zeros((h_px, w_px), dtype=np.float32)

    pixel = torch.cat(pixels_l)
    if len(pixel) == 0:
        empty = bg.view(1, 1, 3).expand(h_px, w_px, 3).cpu().numpy()
        return empty, np.zeros((h_px, w_px), dtype=np.float32)

    absorption = torch.cat(abs_l)
    alpha_f = torch.cat(alpha_l)
    frag_idx = torch.cat(idx_l)

    pixel, s_ord = torch.sort(pixel, stable=True)
    absorption, alpha_f, frag_idx = absorption[s_ord], alpha_f[s_ord], frag_idx[s_ord]

    starts = torch.ones_like(pixel, dtype=torch.bool)
    starts[1:] = pixel[1:] != pixel[:-1]
    total = torch.cumsum(absorption, 0)
    start_of = torch.cummax(torch.where(starts, torch.arange(len(pixel), device=dev), 0), 0).values
    cum_before = total - total[start_of] + absorption[start_of] - absorption
    weight = torch.exp(-(cum_before.to(torch.float32) / float(FIXED_POINT))) * alpha_f

    rgb_flat = torch.zeros((h_px * w_px, 3), dtype=torch.float32, device=dev)
    rgb_flat.scatter_add_(0, pixel[:, None].expand(-1, 3), r_sub[frag_idx] * weight[:, None])
    alpha_flat = torch.zeros(h_px * w_px, dtype=torch.float32, device=dev)
    alpha_flat.scatter_add_(0, pixel, weight)
    alpha_flat = alpha_flat.clamp(0.0, 1.0)
    rgb_flat = (rgb_flat + (1.0 - alpha_flat[:, None]) * bg[None, :]).clamp(0.0, 1.0)
    return rgb_flat.reshape(h_px, w_px, 3).cpu().numpy(), alpha_flat.reshape(h_px, w_px).cpu().numpy()


def render(gaussians: GaussianSet, cameras: list[Camera]) -> list[View]:
    """One median-depth view per camera (100% backward-compatible collider_gen API)."""
    import torch

    means, covariances, opacities = (torch.as_tensor(array, dtype=torch.float32, device=device()) for array in (gaussians.means, gaussians.covariances, gaussians.opacities))
    return [View(camera, median_depth(means, covariances, opacities, camera).cpu().numpy()) for camera in cameras]


def median_depth(means: torch.Tensor, covariances: torch.Tensor, opacities: torch.Tensor, camera: Camera) -> torch.Tensor:
    """Per pixel, the depth where half the light is blocked, 0 where it never is."""
    import torch

    splats = _project(means, covariances, opacities, camera)
    if len(splats.depth) == 0:
        return torch.zeros((camera.size, camera.size), dtype=means.dtype, device=means.device)
    return _first_crossing(*_fragments(splats, camera.size), camera.size)


def _project(
    means: torch.Tensor,
    covariances: torch.Tensor,
    opacities: torch.Tensor,
    camera: Camera,
    *,
    rgbs: torch.Tensor | None = None,
    max_depth: float = math.inf,
) -> _Splats:
    import torch

    rotation = torch.as_tensor(camera.rotation, dtype=means.dtype, device=means.device)
    local = (means - torch.as_tensor(camera.position, dtype=means.dtype, device=means.device)) @ rotation.T
    focal, middle = camera.focal, camera.size / 2
    fov_guard = 1.45 * middle / focal
    keep = (local[:, 2] > NEAR) & (opacities >= MIN_ALPHA)
    if math.isfinite(max_depth):
        keep = keep & (local[:, 2] <= max_depth) & (torch.abs(local[:, 0]) <= fov_guard * local[:, 2]) & (torch.abs(local[:, 1]) <= fov_guard * local[:, 2])

    global_ids = torch.nonzero(keep, as_tuple=False).squeeze(1)
    local, opacities = local[keep], opacities[keep]
    sub_rgb = rgbs[keep] if rgbs is not None else None
    covariances = rotation @ covariances[keep] @ rotation.T
    order = torch.argsort(local[:, 2], stable=True)
    local, covariances, opacities, global_ids = local[order], covariances[order], opacities[order], global_ids[order]
    if sub_rgb is not None:
        sub_rgb = sub_rgb[order]

    x, y, z = local.unbind(1)
    limit = 1.3 * middle / focal
    jacobian = torch.zeros((len(z), 2, 3), dtype=means.dtype, device=means.device)
    jacobian[:, 0, 0] = jacobian[:, 1, 1] = focal / z
    jacobian[:, 0, 2] = -focal * (x / z).clamp(-limit, limit) / z
    jacobian[:, 1, 2] = -focal * (y / z).clamp(-limit, limit) / z
    footprint = jacobian @ covariances @ jacobian.transpose(1, 2) + BLUR * torch.eye(2, dtype=means.dtype, device=means.device)
    xx, xy, yy = footprint[:, 0, 0], footprint[:, 0, 1], footprint[:, 1, 1]
    center = torch.stack([focal * x / z + middle, focal * y / z + middle], 1)

    det = (xx * yy - xy * xy).clamp(min=1e-9)
    reach = torch.sqrt(2 * torch.log((opacities / MIN_ALPHA).clamp(min=1.0001)))[:, None] * torch.sqrt(torch.stack([xx, yy], 1))
    reach = reach.clamp(max=float(camera.size))
    first = torch.ceil(center - reach - 0.5).clamp(min=0, max=camera.size).long()
    last = torch.floor(center + reach - 0.5).clamp(min=-1, max=camera.size - 1).long()
    return _Splats(
        depth=z,
        center=center,
        conic=torch.stack([yy, -xy, xx], 1) / det[:, None],
        opacity=opacities,
        first=first,
        extent=(last - first + 1).clamp(min=0),
        global_id=global_ids,
        rgb=sub_rgb,
    )


def _fragments(splats: _Splats, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pixel, depth, absorption, _, _ = _fragments_extended(splats, size)
    return pixel, depth, absorption


def _fragments_extended(splats: _Splats, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pixel index, depth, integer absorption, float alpha, and splat index in batches of <= CHUNK candidate pixels."""
    import torch

    dev = splats.depth.device
    count = splats.extent[:, 0] * splats.extent[:, 1]
    ends = torch.cumsum(count, 0)
    begins = ends - count
    pixels, depths, absorptions, alphas, indices = [], [], [], [], []
    start = 0
    while start < len(count):
        stop = max(start + 1, int(torch.searchsorted(ends, begins[start] + CHUNK, right=True)))
        index = torch.repeat_interleave(torch.arange(start, stop, device=dev), count[start:stop])
        offset = torch.arange(len(index), device=dev) + begins[start] - begins[index]
        column = splats.first[index, 0] + offset % splats.extent[index, 0]
        row = splats.first[index, 1] + offset // splats.extent[index, 0]
        dx, dy = splats.center[index, 0] - column - 0.5, splats.center[index, 1] - row - 0.5
        conic = splats.conic[index]
        falloff = 0.5 * (conic[:, 0] * dx * dx + conic[:, 2] * dy * dy) + conic[:, 1] * dx * dy
        alpha = (splats.opacity[index] * torch.exp(-falloff.clamp(min=0.0, max=20.0))).clamp(max=MAX_ALPHA)
        hit = (falloff >= 0) & (alpha >= MIN_ALPHA)
        pixels.append((row * size + column)[hit])
        depths.append(splats.depth[index][hit])
        absorptions.append(torch.round(-torch.log1p(-alpha[hit]).double() * FIXED_POINT).long())
        alphas.append(alpha[hit])
        indices.append(index[hit])
        start = stop
    if not pixels:
        empty_l = torch.empty(0, dtype=torch.int64, device=dev)
        empty_f = torch.empty(0, dtype=splats.depth.dtype, device=dev)
        return empty_l, empty_f, empty_l, empty_f, empty_l
    return torch.cat(pixels), torch.cat(depths), torch.cat(absorptions), torch.cat(alphas), torch.cat(indices)


def _first_crossing(pixel: torch.Tensor, depth: torch.Tensor, absorption: torch.Tensor, size: int) -> torch.Tensor:
    """Per pixel, the depth of the first fragment at which half the light is blocked, 0 where none is."""
    import torch

    median = torch.zeros(size * size, dtype=depth.dtype, device=depth.device)
    if len(pixel) == 0:
        return median.reshape(size, size)
    pixel, sorted_by_pixel = torch.sort(pixel, stable=True)
    depth, absorption = depth[sorted_by_pixel], absorption[sorted_by_pixel]
    starts = torch.ones_like(pixel, dtype=torch.bool)
    starts[1:] = pixel[1:] != pixel[:-1]
    total = torch.cumsum(absorption, 0)
    start_of = torch.cummax(torch.where(starts, torch.arange(len(pixel), device=pixel.device), 0), 0).values
    blocked = total - total[start_of] + absorption[start_of] >= round(math.log(2) * FIXED_POINT)
    crossing = blocked & (starts | ~torch.roll(blocked, 1))
    median[pixel[crossing]] = depth[crossing]
    return median.reshape(size, size)
