"""Scan-agnostic floor elevation estimation and medial-axis virtual camera trajectory planning."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Sequence

import attrs
import numpy as np

from arena_assets.impl.collider_gen import cameras as cg_cameras
from arena_assets.impl.collider_gen.cameras import Camera


@attrs.frozen
class FloorElevationGrid:
    """Spatially varying local floor elevation `z_floor(x, y)` on a regular 2D grid."""

    z_grid: np.ndarray
    walk_mask: np.ndarray
    x0: float
    y0: float
    cell_m: float

    def lookup(self, pts_xy: np.ndarray) -> np.ndarray:
        """Evaluate `z_floor(x, y)` for `(N, 2)` world XY points."""
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        ny, nx = self.z_grid.shape
        ix = np.clip(((pts[:, 0] - self.x0) / self.cell_m).astype(np.int32), 0, nx - 1)
        iy = np.clip(((pts[:, 1] - self.y0) / self.cell_m).astype(np.int32), 0, ny - 1)
        return self.z_grid[iy, ix]


@attrs.frozen
class PlannedCamera:
    """A virtual perspective camera placed along a walkable floor medial axis."""

    cam_id: str
    spot_idx: int
    position: tuple[float, float, float]
    floor_z: float
    yaw_deg: float
    pitch_deg: float
    camera: Camera


def estimate_floor_elevation_grid(
    points_xyz: np.ndarray,
    bounds_xy: tuple[float, float, float, float] | None = None,
    *,
    cell_m: float = 0.5,
    floor_quantile: float = 0.08,
    walk_mask: np.ndarray | None = None,
) -> FloorElevationGrid:
    """Estimate continuous local floor elevation `z_floor(x, y)` across flat or multi-ramp/sloped 3D scans."""
    pts = np.asarray(points_xyz, dtype=np.float32)
    if len(pts) == 0:
        raise ValueError("points_xyz must be non-empty")

    if bounds_xy is None:
        bx0, by0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        bx1, by1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    else:
        bx0, by0, bx1, by1 = bounds_xy

    x0 = math.floor(bx0) - 1.0
    y0 = math.floor(by0) - 1.0
    nx = max(2, int(math.ceil((bx1 + 1.0 - x0) / cell_m)))
    ny = max(2, int(math.ceil((by1 + 1.0 - y0) / cell_m)))

    ix = np.floor((pts[:, 0] - x0) / cell_m).astype(np.int32)
    iy = np.floor((pts[:, 1] - y0) / cell_m).astype(np.int32)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix, iy, pz = ix[valid], iy[valid], pts[valid, 2]

    z_grid = np.full((ny, nx), np.nan, dtype=np.float32)
    if len(pz) > 0:
        flat_idx = iy * nx + ix
        lex = np.lexsort((pz, flat_idx))
        flat_sorted = flat_idx[lex]
        z_lex = pz[lex]
        uniq_cells, starts, counts = np.unique(flat_sorted, return_index=True, return_counts=True)
        q_offsets = np.minimum(counts - 1, (counts * floor_quantile).astype(np.int32))
        z_grid.ravel()[uniq_cells] = z_lex[starts + q_offsets]

    occupied = ~np.isnan(z_grid)
    if walk_mask is None:
        wmask = occupied.copy()
    else:
        wmask = np.asarray(walk_mask, dtype=bool)
        if wmask.shape != (ny, nx):
            raise ValueError(f"walk_mask shape {wmask.shape} does not match grid {(ny, nx)}")

    # Fill missing cells from nearest valid floor cells and apply light 3x3 min + box smoothing
    z_filled = _fill_nan_nearest(z_grid)
    z_min3 = _min_filter_3x3(z_filled)
    z_smooth = _box_blur_3x3(z_min3).astype(np.float32)
    return FloorElevationGrid(z_grid=z_smooth, walk_mask=wmask, x0=x0, y0=y0, cell_m=cell_m)


def _fill_nan_nearest(grid: np.ndarray) -> np.ndarray:
    missing = np.isnan(grid)
    if not np.any(missing):
        return grid.copy()
    if np.all(missing):
        return np.zeros_like(grid, dtype=np.float32)
    if importlib.util.find_spec("scipy") is not None:
        from scipy import ndimage

        inds = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
        assert isinstance(inds, np.ndarray)
        return grid[tuple(inds)].astype(np.float32)

    vy, vx = np.nonzero(~missing)
    vals = grid[vy, vx]
    my, mx = np.nonzero(missing)
    out = grid.copy()
    for y_i, x_i in zip(my.tolist(), mx.tolist(), strict=True):
        d2 = (vy - y_i) ** 2 + (vx - x_i) ** 2
        out[y_i, x_i] = vals[int(np.argmin(d2))]
    return out.astype(np.float32)


def _min_filter_3x3(grid: np.ndarray) -> np.ndarray:
    padded = np.pad(grid, 1, mode="edge")
    h, w = grid.shape
    acc = grid.copy()
    for dy in range(3):
        for dx in range(3):
            acc = np.minimum(acc, padded[dy : dy + h, dx : dx + w])
    return acc


def _box_blur_3x3(grid: np.ndarray) -> np.ndarray:
    padded = np.pad(grid, 1, mode="edge")
    h, w = grid.shape
    acc = np.zeros_like(grid, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            acc += padded[dy : dy + h, dx : dx + w]
    return (acc / 9.0).astype(np.float32)


def _medial_skeleton(mask: np.ndarray) -> np.ndarray:
    """Compute binary medial skeleton of walkable mask (uses `skimage` when installed, else Chamfer distance ridge)."""
    if importlib.util.find_spec("skimage") is not None:
        sk_morph = importlib.import_module("skimage.morphology")
        return np.asarray(sk_morph.medial_axis(mask), dtype=bool)

    # Pure-NumPy Chamfer 3-4 distance transform + local ridge maxima
    h, w = mask.shape
    inf = h + w + 10
    dist = np.where(mask, inf, 0).astype(np.int32)
    for r in range(h):
        for c in range(w):
            if dist[r, c] == 0:
                continue
            best = dist[r, c]
            if r > 0:
                best = min(best, dist[r - 1, c] + 3)
                if c > 0:
                    best = min(best, dist[r - 1, c - 1] + 4)
                if c + 1 < w:
                    best = min(best, dist[r - 1, c + 1] + 4)
            if c > 0:
                best = min(best, dist[r, c - 1] + 3)
            dist[r, c] = best
    for r in range(h - 1, -1, -1):
        for c in range(w - 1, -1, -1):
            if dist[r, c] == 0:
                continue
            best = dist[r, c]
            if r + 1 < h:
                best = min(best, dist[r + 1, c] + 3)
                if c + 1 < w:
                    best = min(best, dist[r + 1, c + 1] + 4)
                if c > 0:
                    best = min(best, dist[r + 1, c - 1] + 4)
            if c + 1 < w:
                best = min(best, dist[r, c + 1] + 3)
            dist[r, c] = best

    padded = np.pad(dist, 1, mode="constant", constant_values=0)
    max_nb = np.zeros_like(dist)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            max_nb = np.maximum(max_nb, padded[dy : dy + h, dx : dx + w])
    return (dist > 0) & (dist >= max_nb)


def plan_medial_cameras(
    walkable_mask: np.ndarray,
    x0: float,
    y0: float,
    cell_m: float,
    floor_grid: FloorElevationGrid | None = None,
    *,
    spacing_m: float = 4.2,
    eye_height_m: float = 1.30,
    pitch_deg: float = -8.0,
    image_size: int = 768,
    fov_deg: float = 80.0,
    yaws_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
) -> list[PlannedCamera]:
    """Generate scan-agnostic virtual cameras along the medial axis of `walkable_mask`."""
    mask = np.asarray(walkable_mask, dtype=bool)
    ny, nx = mask.shape
    skel = _medial_skeleton(mask)
    sy, sx = np.nonzero(skel)
    if len(sx) == 0:
        sy, sx = np.nonzero(mask)
    if len(sx) == 0:
        raise ValueError("walkable_mask contains no True cells")

    xs = x0 + (np.arange(nx) + 0.5) * cell_m
    ys = y0 + (np.arange(ny) + 0.5) * cell_m
    pts_xy = np.column_stack([xs[sx], ys[sy]])
    order = np.argsort(pts_xy[:, 1] * 1000.0 + pts_xy[:, 0])
    pts_xy = pts_xy[order]

    chosen: list[np.ndarray] = []
    for p in pts_xy:
        if not chosen or min(float(np.linalg.norm(p - q)) for q in chosen) >= spacing_m:
            chosen.append(p)

    spots = np.asarray(chosen, dtype=np.float64)
    spot_zs = floor_grid.lookup(spots) if floor_grid is not None else np.zeros(len(spots), dtype=np.float32)

    fov_rad = math.radians(fov_deg)
    pitch_rad = math.radians(pitch_deg)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)

    planned: list[PlannedCamera] = []
    for s_idx, ((cx, cy), fz) in enumerate(zip(spots.tolist(), spot_zs.tolist(), strict=True)):
        pos_arr = np.array([cx, cy, float(fz) + eye_height_m], dtype=np.float64)
        pos_tuple = (round(float(pos_arr[0]), 4), round(float(pos_arr[1]), 4), round(float(pos_arr[2]), 4))
        for q_idx, yaw_deg in enumerate(yaws_deg):
            yaw = math.radians(float(yaw_deg))
            fwd = np.array([cp * math.cos(yaw), cp * math.sin(yaw), sp], dtype=np.float64)
            cam = cg_cameras.level(pos_arr, fwd, image_size, fov_rad)
            planned.append(
                PlannedCamera(
                    cam_id=f"cam_{s_idx:03d}_q{q_idx}",
                    spot_idx=s_idx,
                    position=pos_tuple,
                    floor_z=round(float(fz), 4),
                    yaw_deg=float(yaw_deg),
                    pitch_deg=float(pitch_deg),
                    camera=cam,
                )
            )
    return planned
