"""A scan collider in the world frame, and points sampled densely on its surface."""

from __future__ import annotations

import math
from pathlib import Path

import attrs
import numpy as np
from numpy.typing import NDArray

from arena_assets.utils.mesh_io import read_mesh


@attrs.frozen
class WorldMesh:
    """Triangles in the world frame (z up, metres)."""

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]

    @classmethod
    def load(cls, path: Path, world_T_object: NDArray[np.float64]) -> WorldMesh:
        pts, faces = read_mesh(path)
        verts = np.asarray(pts, dtype=np.float64) @ world_T_object[:3, :3].T + world_T_object[:3, 3]
        return cls(vertices=verts, faces=np.asarray(faces, dtype=np.int64))

    @classmethod
    def merged(cls, meshes: list[WorldMesh]) -> WorldMesh:
        if not meshes:
            return cls(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
        offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
        return cls(
            vertices=np.concatenate([m.vertices for m in meshes]),
            faces=np.concatenate([m.faces + off for m, off in zip(meshes, offsets, strict=True)]),
        )


@attrs.frozen
class SurfaceSamples:
    """Points on a mesh no farther apart than the sampling spacing, and whether the surface there faces up."""

    points: NDArray[np.float32]
    up: NDArray[np.bool_]


def sample_surface(mesh: WorldMesh, spacing: float, min_up_cos: float, bounds: tuple[float, float, float, float] | None = None) -> SurfaceSamples:
    """Points on every triangle (whose footprint meets ``bounds``, if given) on a lattice of edge at most ``spacing``.

    A thin upright face leaves an 8-connected trail of raster cells when ``spacing`` is under the cell edge, so a
    4-connected fill cannot slip through it.
    """
    tri = mesh.vertices[mesh.faces]
    if bounds is not None:
        lo = tri[:, :, :2].min(axis=1)
        hi = tri[:, :, :2].max(axis=1)
        keep = (hi[:, 0] >= bounds[0]) & (lo[:, 0] <= bounds[2]) & (hi[:, 1] >= bounds[1]) & (lo[:, 1] <= bounds[3])
        tri = tri[keep]
    if len(tri) == 0:
        return SurfaceSamples(points=np.zeros((0, 3), dtype=np.float32), up=np.zeros(0, dtype=bool))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    valid = length > 1e-12
    up = np.zeros(len(tri), dtype=bool)
    up[valid] = normal[valid, 2] / length[valid] >= min_up_cos
    longest = np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)), np.linalg.norm(a - c, axis=1))
    steps = np.maximum(1, np.ceil(longest / spacing)).astype(np.int64)

    points: list[NDArray[np.float32]] = []
    flags: list[NDArray[np.bool_]] = []
    for k in np.unique(steps):
        sel = np.flatnonzero((steps == k) & valid)
        if len(sel) == 0:
            continue
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        lattice = (i + j) <= k
        u = (i[lattice] / k).astype(np.float64)
        v = (j[lattice] / k).astype(np.float64)
        for chunk in np.array_split(sel, max(1, math.ceil(len(sel) * len(u) / 4_000_000))):
            p = a[chunk, None, :] + u[None, :, None] * (b[chunk] - a[chunk])[:, None, :] + v[None, :, None] * (c[chunk] - a[chunk])[:, None, :]
            points.append(p.reshape(-1, 3).astype(np.float32))
            flags.append(np.repeat(up[chunk], len(u)))
    return SurfaceSamples(points=np.concatenate(points), up=np.concatenate(flags))
