"""A top-down cell grid: polygons in, polygons out."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import attrs
import cv2
import numpy as np
import shapely
from numpy.typing import NDArray
from scipy import ndimage
from shapely.geometry.base import BaseGeometry

_SHIFT = 4
"""Sub-pixel bits for OpenCV drawing."""


@attrs.frozen
class Grid:
    """Cell ``(row, col)`` covers ``x0 + col * res .. + res`` and ``y0 + row * res .. + res`` (row 0 is the south edge)."""

    x0: float
    y0: float
    res: float
    width: int
    height: int

    @classmethod
    def covering(cls, bounds: tuple[float, float, float, float], res: float, pad: float) -> Grid:
        x0 = math.floor((bounds[0] - pad) / res) * res
        y0 = math.floor((bounds[1] - pad) / res) * res
        return cls(x0=x0, y0=y0, res=res, width=int(math.ceil((bounds[2] + pad - x0) / res)), height=int(math.ceil((bounds[3] + pad - y0) / res)))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def index(self, xy: NDArray[np.floating]) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
        """Flat cell index of each point, and whether it lies on the grid."""
        col = np.floor((xy[:, 0] - self.x0) / self.res).astype(np.int64)
        row = np.floor((xy[:, 1] - self.y0) / self.res).astype(np.int64)
        inside = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        return np.where(inside, row * self.width + col, 0), inside

    def _pixels(self, coords: Iterable[Sequence[float]]) -> NDArray[np.int32]:
        """OpenCV pixel coordinates (cell centres on integers), fixed-point."""
        scale = 1 << _SHIFT
        return np.array([[round(((c[0] - self.x0) / self.res - 0.5) * scale), round(((c[1] - self.y0) / self.res - 0.5) * scale)] for c in coords], dtype=np.int32)

    def fill(self, geom: BaseGeometry) -> NDArray[np.bool_]:
        """Cells whose centre ``geom``'s polygons cover."""
        mask = np.zeros(self.shape, dtype=np.uint8)
        for poly in shapely.get_parts(geom):
            if isinstance(poly, shapely.Polygon) and not poly.is_empty:
                cv2.fillPoly(mask, [self._pixels(poly.exterior.coords)], (1,), lineType=cv2.LINE_8, shift=_SHIFT)
                for hole in poly.interiors:
                    cv2.fillPoly(mask, [self._pixels(hole.coords)], (0,), lineType=cv2.LINE_8, shift=_SHIFT)
        return mask > 0

    def stroke(self, lines: Iterable[Sequence[Sequence[float]]]) -> NDArray[np.bool_]:
        """Cells an 8-connected line along each polyline passes through."""
        mask = np.zeros(self.shape, dtype=np.uint8)
        for line in lines:
            if len(line) >= 2:
                cv2.polylines(mask, [self._pixels(line)], False, (1,), thickness=1, lineType=cv2.LINE_8, shift=_SHIFT)
        return mask > 0

    def polygons(self, mask: NDArray[np.bool_]) -> BaseGeometry:
        """The union of ``mask``'s cells as polygons.

        Marching squares at level 0.5 puts every contour on cell edges (corners cut by an eighth of a cell), so a ring
        of cells one cell wide still has an outer and an inner contour apart; inside an even number of contours is
        outside.
        """
        if not mask.any():
            return shapely.Polygon()
        from skimage import measure

        rings = [shapely.make_valid(shapely.Polygon(np.column_stack([self.x0 + (c[:, 1] - 0.5) * self.res, self.y0 + (c[:, 0] - 0.5) * self.res]))) for c in measure.find_contours(np.pad(mask, 1).astype(np.float32), 0.5) if len(c) >= 4]
        return even_odd(rings)


def even_odd(rings: Sequence[BaseGeometry]) -> BaseGeometry:
    """The area inside an odd number of ``rings`` (closed curves that do not cross)."""
    if not rings:
        return shapely.Polygon()
    tree = shapely.STRtree(rings)
    depth = np.zeros(len(rings), dtype=np.int64)
    for i, j in zip(*tree.query(rings, predicate="within"), strict=True):
        if i != j:
            depth[i] += 1
    out: BaseGeometry = shapely.Polygon()
    for d in range(int(depth.max()) + 1):
        level = shapely.union_all([rings[int(i)] for i in np.flatnonzero(depth == d)])
        out = shapely.union(out, level) if d % 2 == 0 else shapely.difference(out, level)
    return shapely.make_valid(out)


def distance(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Each cell's distance (cells) to the nearest cell outside ``mask``: 0 outside it."""
    return np.asarray(ndimage.distance_transform_edt(mask), dtype=np.float64)


def nearest(mask: NDArray[np.bool_]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The row and column of each cell's nearest cell outside ``mask``."""
    rows, cols = np.asarray(ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True), dtype=np.intp)
    return rows, cols


def components(mask: NDArray[np.bool_], structure: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    """The connected parts of ``mask`` numbered from 1 (0 outside it), and how many there are."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    ndimage.label(mask, structure=structure, output=labels)
    return labels, int(labels.max())
