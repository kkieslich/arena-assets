"""What the collider says about each cell near a level's floor outline: floor height, walkable or not, in the way or not."""

from __future__ import annotations

import attrs
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from arena_assets.impl.scan_floor.mesh import SurfaceSamples
from arena_assets.impl.scan_floor.options import FloorOptions
from arena_assets.impl.scan_floor.raster import Grid


@attrs.frozen
class LevelSurface:
    """Per cell of ``grid``, measured within ``options.band`` of the floor outline and in carved footprints (NaN /
    False elsewhere)."""

    grid: Grid
    floor_z: NDArray[np.float32]
    """The local floor height: the collider's own floor where it has one, else the nearest measured cell's."""
    seen: NDArray[np.bool_]
    """The collider has floor in the cell."""
    supported: NDArray[np.bool_]
    """The collider has floor or the rounded foot of a face in the cell (carved footprints count too)."""
    lip: NDArray[np.bool_]
    """The floor height drops by more than ``options.max_lip`` to a neighbouring cell (the top edge of a step or a drop)."""
    blocked: NDArray[np.bool_]
    """The collider has a face at walking height over the local floor."""

    @property
    def walkable(self) -> NDArray[np.bool_]:
        return self.supported & ~self.lip & ~self.blocked


def measure(samples: SurfaceSamples, grid: Grid, floor: NDArray[np.bool_], ignore: NDArray[np.bool_], options: FloorOptions) -> LevelSurface:
    """Measure the cells within ``options.band`` of the outline of ``floor`` (cells) and those in ``ignore``.

    In ``ignore`` (cells of carved objects, which have their own colliders) the collider is left out and the floor
    runs on at the height around it.
    """
    band_cells = options.cells(options.band)
    region = ((ndimage.distance_transform_edt(~floor) <= band_cells) & (ndimage.distance_transform_edt(floor) <= band_cells)) | ignore
    idx, inside = grid.index(samples.points[:, :2])
    keep = inside & region.ravel()[idx] & ~ignore.ravel()[idx]
    idx, z, up = idx[keep], samples.points[keep, 2].astype(np.float64), samples.up[keep]

    coarse = _coarse_floor(grid, idx[up], z[up], floor, options).ravel()
    raw = np.full(grid.width * grid.height, np.nan, dtype=np.float32)
    near = up & (np.abs(z - coarse[idx]) <= options.prior_reach)
    if near.any():
        ci, cz = idx[near], z[near]
        order = np.lexsort((np.abs(cz - coarse[ci]), ci))
        first = np.unique(ci[order], return_index=True)[1]
        raw[ci[order][first]] = cz[order][first]
    raw = raw.reshape(grid.shape)
    seen = ~np.isnan(raw) & region
    floor_z = _fill_nearest(np.where(seen, raw, np.nan), region)

    height = z - floor_z.ravel()[idx]
    low = (height >= -options.max_lip) & (height < options.face_low)
    face = (height >= options.face_low) & (height <= options.high)
    blocked = _cells(grid, idx[face])
    fillet = ndimage.distance_transform_edt(~blocked) <= options.cells(options.fillet)
    return LevelSurface(
        grid=grid,
        floor_z=floor_z,
        seen=seen,
        supported=seen | ignore | (_cells(grid, idx[low]) & fillet),
        lip=_lip(floor_z, options.max_lip),
        blocked=blocked,
    )


def _cells(grid: Grid, idx: NDArray[np.int64]) -> NDArray[np.bool_]:
    out = np.zeros(grid.width * grid.height, dtype=bool)
    out[idx] = True
    return out.reshape(grid.shape)


def _coarse_floor(grid: Grid, idx: NDArray[np.int64], z: NDArray[np.float64], floor: NDArray[np.bool_], options: FloorOptions) -> NDArray[np.float64]:
    """Per cell, a low quantile of the floor samples inside the old floor in its ``prior_cell`` block; a block without
    any takes the nearest block's."""
    block = max(1, round(options.prior_cell / grid.res))
    bw, bh = -(-grid.width // block), -(-grid.height // block)
    on_floor = floor.ravel()[idx]
    row, col = np.divmod(idx[on_floor], grid.width)
    b = (row // block) * bw + col // block
    bz = z[on_floor]
    coarse = np.full(bw * bh, np.nan)
    if len(b):
        order = np.lexsort((bz, b))
        bs, zs = b[order], bz[order]
        uniq, start, count = np.unique(bs, return_index=True, return_counts=True)
        coarse[uniq] = zs[start + np.minimum(count - 1, (count * options.prior_quantile).astype(np.int64))]
    coarse = coarse.reshape(bh, bw)
    missing = np.isnan(coarse)
    if missing.all():
        coarse[:] = 0.0
    elif missing.any():
        near_idx = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
        coarse = coarse[tuple(near_idx)]
    return np.repeat(np.repeat(coarse, block, axis=0), block, axis=1)[: grid.height, : grid.width]


def _fill_nearest(values: NDArray[np.float32], where: NDArray[np.bool_]) -> NDArray[np.float32]:
    """``values`` in ``where``, a NaN cell taking the nearest known value; NaN elsewhere."""
    known = ~np.isnan(values)
    if not known.any():
        return values
    near_idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return np.where(where, values[tuple(near_idx)], np.nan).astype(np.float32)


def _lip(floor_z: NDArray[np.float32], max_lip: float) -> NDArray[np.bool_]:
    """The higher cell of every 4-neighbour pair whose floor heights differ by more than ``max_lip``: one cell is enough
    to keep a 4-connected fill on its own side, and the floor along the foot of the step stays whole."""
    out = np.zeros(floor_z.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        for axis in (0, 1):
            diff = np.nan_to_num(np.diff(floor_z, axis=axis), nan=0.0)
            first = [(0, 0), (0, 0)]
            first[axis] = (0, 1)
            second = [(0, 0), (0, 0)]
            second[axis] = (1, 0)
            out |= np.pad(diff < -max_lip, first) | np.pad(diff > max_lip, second)
    return out
