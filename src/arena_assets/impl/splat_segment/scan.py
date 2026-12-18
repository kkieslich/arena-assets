"""Read a 3DGS scan bundle for detection: one level's zones, walls, and flights from ``world.yaml``, the scan splat in the world frame, and top-down rasters of them."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from arena_assets.impl import collider
from arena_assets.impl.collider_gen import gaussians as cg_gaussians
from arena_assets.impl.collider_gen.gaussians import GaussianSet
from arena_assets.impl.splat_segment.walls import Point2D, WallChain2D
from arena_assets.utils.mesh_io import read_mesh

STEEP_RAMP_GRADE = 0.12
"""A ramp steeper than this (rise over length) counts as a flight: no camera stands on it and no tactile strip is searched on it."""

_FLIGHT_KEYS = ("stairs", "escalators", "ramps")
_AXIS_OF_MOUTH_SIDE: dict[str, tuple[float, float]] = {"-y": (0.0, 1.0), "+y": (0.0, -1.0), "-x": (1.0, 0.0), "+x": (-1.0, 0.0)}


@dataclass(frozen=True)
class Flight:
    """Footprint of one authored stair, escalator, or ramp half on the level."""

    name: str
    kind: str
    corners: tuple[Point2D, ...]
    length: float
    rise: float

    @property
    def steep(self) -> bool:
        """Stairs and escalators always, ramps above ``STEEP_RAMP_GRADE``."""
        if self.kind != "ramp":
            return True
        return self.length > 0.0 and abs(self.rise) / self.length > STEEP_RAMP_GRADE


@dataclass(frozen=True)
class ScanLevel:
    """The parts of one ``world.yaml`` level that detection needs."""

    zones: tuple[tuple[Point2D, ...], ...]
    walls: tuple[WallChain2D, ...]
    flights: tuple[Flight, ...]
    objects: tuple[dict[str, object], ...]

    def bounds(self) -> tuple[float, float, float, float]:
        """``(x0, y0, x1, y1)`` of the zones, or of the walls when the level has no zones."""
        pts = [p for ring in self.zones for p in ring] or [p for w in self.walls for p in w.path]
        if not pts:
            raise ValueError("level has neither zones nor walls to bound the scan")
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def wall_segments(self) -> list[tuple[Point2D, Point2D]]:
        """Every wall as straight 2D segments, closed rings closed."""
        segs: list[tuple[Point2D, Point2D]] = []
        for wall in self.walls:
            pts = wall.path
            if len(pts) < 2:
                continue
            segs.extend((pts[i], pts[i + 1]) for i in range(len(pts) - 1))
            if wall.closed and pts[0] != pts[-1]:
                segs.append((pts[-1], pts[0]))
        return segs

    def long_wall_segments(self, min_span_m: float = 4.5) -> list[tuple[Point2D, Point2D]]:
        """Segments of the wall chains spanning at least ``min_span_m``: the building shell rather than a furniture outline."""
        long_walls = [w for w in self.walls if len(w.path) >= 2 and _span(w.path) >= min_span_m]
        return ScanLevel(zones=(), walls=tuple(long_walls), flights=(), objects=()).wall_segments()


def _span(pts: Sequence[Point2D]) -> float:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def _point(raw: object) -> Point2D | None:
    if isinstance(raw, dict):
        return (float(raw.get("x", 0.0)), float(raw.get("y", 0.0)))
    if isinstance(raw, list | tuple) and len(raw) >= 2:
        return (float(raw[0]), float(raw[1]))
    return None


def _flight(kind: str, raw: dict[str, object]) -> Flight | None:
    mouth = _point(raw.get("mouth"))
    size = raw.get("size")
    axis = _AXIS_OF_MOUTH_SIDE.get(str(raw.get("mouth_side", "")))
    if mouth is None or axis is None or not isinstance(size, list | tuple) or len(size) < 2:
        return None
    length, width = float(size[0]), float(size[1])
    ax, ay = axis
    nx, ny = -ay, ax
    half = 0.5 * width

    def local(along: float, across: float) -> Point2D:
        return (mouth[0] + along * ax + across * nx, mouth[1] + along * ay + across * ny)

    return Flight(
        name=str(raw.get("name", "")),
        kind=kind,
        corners=(local(0.0, -half), local(length, -half), local(length, half), local(0.0, half)),
        length=length,
        rise=float(raw.get("rise", 0.0) or 0.0),
    )


def read_scan_level(world_doc: dict[str, object], level_index: int = 0) -> ScanLevel:
    """Parse zones, walls, flights, and objects of ``levels[level_index]`` of a loaded ``world.yaml``."""
    levels = world_doc.get("levels")
    if not isinstance(levels, list) or len(levels) <= level_index or not isinstance(levels[level_index], dict):
        raise ValueError(f"world.yaml has no level {level_index}")
    level: dict[str, object] = levels[level_index]

    zones: list[tuple[Point2D, ...]] = []
    for zone in _items(level.get("zones")):
        ring = tuple(p for p in (_point(q) for q in _items(zone.get("polygon"))) if p is not None)
        if len(ring) >= 3:
            zones.append(ring)

    walls: list[WallChain2D] = []
    for wall in _items(level.get("walls")):
        path = tuple(p for p in (_point(q) for q in _items(wall.get("path"))) if p is not None)
        if len(path) >= 2:
            walls.append(WallChain2D(path=path, closed=bool(wall.get("closed", False)), kind=str(wall.get("kind", "scan_boundary"))))

    flights: list[Flight] = []
    for key in _FLIGHT_KEYS:
        kind = key.removesuffix("s") if key != "stairs" else "stairs"
        for raw in _items(level.get(key)):
            kind_here = str(raw.get("kind", kind))
            fl = _flight(kind_here, raw)
            if fl is not None:
                flights.append(fl)

    objects = tuple(o for o in _items(level.get("objects")))
    return ScanLevel(zones=tuple(zones), walls=tuple(walls), flights=tuple(flights), objects=objects)


def _items(raw: object) -> list[dict[str, object]] | list[object]:
    return list(raw) if isinstance(raw, list) else []


def model_name_of(entry: dict[str, object]) -> str:
    """Bundle directory name of a ``world.yaml`` object's model (``Common/Object/foo`` and ``foo`` both name ``foo``)."""
    return str(entry.get("model", "")).split("/")[-1]


def find_scan_object(level: ScanLevel, assets_object_root: Path, name: str | None = None) -> dict[str, object]:
    """The level object holding the scan: named ``name``, else the only one whose bundle has a splat and a collider mesh."""
    if name is not None:
        entry = next((o for o in level.objects if str(o.get("name", "")) == name), None)
        if entry is None:
            raise ValueError(f"no object named {name!r} in the level")
        return entry
    found = [o for o in level.objects if _is_scan_bundle(assets_object_root / model_name_of(o), model_name_of(o))]
    if len(found) != 1:
        names = [str(o.get("name", "")) for o in found]
        raise ValueError(f"expected exactly one object whose bundle has a splat and {collider.SUFFIX}, found {names}: name it with --scan-object")
    return found[0]


def _is_scan_bundle(bundle_dir: Path, model: str) -> bool:
    has_splat = any((bundle_dir / f"{model}{ext}").is_file() for ext in (".gaussians.usdc", ".usda", ".usdc", ".usd"))
    return has_splat and (bundle_dir / f"{model}{collider.SUFFIX}").is_file()


def pose_matrix(pose: tuple[float, float, float, float]) -> np.ndarray:
    """4x4 world-from-object transform of ``(x, y, z, yaw)``."""
    x, y, z, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0, x], [s, c, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)


def load_scan_gaussians(bundle_dir: Path, model: str, world_T_bundle: np.ndarray) -> GaussianSet:
    """The scan's Gaussians with DC colours, moved into the world frame."""
    g_bundle = cg_gaussians.load(bundle_dir, model, with_rgb=True)
    rot = np.asarray(world_T_bundle[:3, :3], dtype=np.float64)
    return g_bundle.transformed(rot, np.asarray(world_T_bundle[:3, 3], dtype=np.float64))


def collider_points_world(bundle_dir: Path, model: str, world_T_bundle: np.ndarray) -> np.ndarray | None:
    """Vertices of the scan's collider mesh in the world frame (the cleanest floor samples a scan has), or ``None``."""
    path = bundle_dir / f"{model}{collider.SUFFIX}"
    if not path.is_file():
        return None
    pts, _ = read_mesh(path)
    return np.asarray(pts, dtype=np.float64) @ world_T_bundle[:3, :3].T + world_T_bundle[:3, 3]


@dataclass(frozen=True)
class Raster:
    """A top-down image grid: column 0 at ``x0``, row 0 at ``y_top`` (north up), ``res`` meters per pixel."""

    x0: float
    y_top: float
    res: float
    width: int
    height: int

    @classmethod
    def covering(cls, bounds: tuple[float, float, float, float], res: float, pad: float = 1.0) -> Raster:
        x0 = math.floor(bounds[0]) - pad
        y0 = math.floor(bounds[1]) - pad
        x1 = math.ceil(bounds[2]) + pad
        y1 = math.ceil(bounds[3]) + pad
        return cls(x0=x0, y_top=y1, res=res, width=int(round((x1 - x0) / res)), height=int(round((y1 - y0) / res)))

    @property
    def y0(self) -> float:
        return self.y_top - self.height * self.res

    def to_px(self, pts: Iterable[Point2D]) -> list[tuple[float, float]]:
        return [((x - self.x0) / self.res, (self.y_top - y) / self.res) for x, y in pts]

    def pixel(self, x: float, y: float) -> tuple[int, int]:
        """``(col, row)`` of the pixel holding world point ``(x, y)``."""
        return int(math.floor((x - self.x0) / self.res)), int(math.floor((self.y_top - y) / self.res))

    def sample(self, mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Values of ``mask`` at world points, ``False`` outside the raster."""
        cols = np.floor((np.asarray(xs) - self.x0) / self.res).astype(np.int64)
        rows = np.floor((self.y_top - np.asarray(ys)) / self.res).astype(np.int64)
        inside = (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height)
        out = np.zeros(np.shape(xs), dtype=bool)
        out[inside] = mask[rows[inside], cols[inside]]
        return out


def floor_mask(
    level: ScanLevel,
    raster: Raster,
    *,
    wall_clearance_m: float,
    flight_clearance_m: float,
    excluded_flight: Callable[[Flight], bool],
) -> np.ndarray:
    """Zones, minus a band of ``wall_clearance_m`` around every wall and ``flight_clearance_m`` around excluded flights, as an H x W bool image."""
    img = Image.new("L", (raster.width, raster.height), 0)
    draw = ImageDraw.Draw(img)
    for ring in level.zones:
        draw.polygon(raster.to_px(ring), fill=255)
    for fl in level.flights:
        if excluded_flight(fl):
            draw.polygon(raster.to_px(fl.corners), fill=0)
            _stroke_ring(draw, raster, fl.corners, flight_clearance_m, fill=0)
    for a, b in level.wall_segments():
        _stroke(draw, raster, (a, b), wall_clearance_m, fill=0)
    return np.asarray(img, dtype=np.uint8) > 127


def zones_mask(level: ScanLevel, raster: Raster, grow_m: float = 0.0) -> np.ndarray:
    """The zones grown by ``grow_m``, as an H x W bool image."""
    img = Image.new("L", (raster.width, raster.height), 0)
    draw = ImageDraw.Draw(img)
    for ring in level.zones:
        draw.polygon(raster.to_px(ring), fill=255)
        if grow_m > 0.0:
            _stroke_ring(draw, raster, ring, grow_m, fill=255)
    return np.asarray(img, dtype=np.uint8) > 127


def _stroke(draw: ImageDraw.ImageDraw, raster: Raster, seg: Sequence[Point2D], radius_m: float, *, fill: int) -> None:
    """Paint a segment buffered by ``radius_m`` with round caps."""
    r_px = radius_m / raster.res
    pts = raster.to_px(seg)
    if r_px > 0.5:
        draw.line(pts, fill=fill, width=max(1, int(round(2.0 * r_px))))
        for px, py in pts:
            draw.ellipse((px - r_px, py - r_px, px + r_px, py + r_px), fill=fill)
    else:
        draw.line(pts, fill=fill, width=1)


def _stroke_ring(draw: ImageDraw.ImageDraw, raster: Raster, ring: Sequence[Point2D], radius_m: float, *, fill: int) -> None:
    closed = [*ring, ring[0]]
    for i in range(len(ring)):
        _stroke(draw, raster, (closed[i], closed[i + 1]), radius_m, fill=fill)


def erode_square(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary erosion by a ``(2r+1)`` square: a pixel stays when its whole window is set (separable integer box counts)."""
    src = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return src.copy()
    out = np.empty_like(src)
    strip = 2048
    for r0 in range(0, src.shape[0], strip):
        lo, hi = max(0, r0 - radius), min(src.shape[0], r0 + strip + radius)
        holes = (~src[lo:hi]).astype(np.int32)
        counts = _window_sum(_window_sum(holes, radius, axis=0), radius, axis=1)
        out[r0 : min(src.shape[0], r0 + strip)] = counts[r0 - lo : r0 - lo + min(strip, src.shape[0] - r0)] == 0
    return out


def _window_sum(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0), (0, 0)]
    pad[axis] = (radius + 1, radius)
    csum = np.cumsum(np.pad(arr, pad, mode="edge"), axis=axis, dtype=np.int64)
    k = 2 * radius + 1
    n = arr.shape[axis]
    hi = np.take(csum, np.arange(k, k + n), axis=axis)
    lo = np.take(csum, np.arange(0, n), axis=axis)
    return (hi - lo).astype(np.int32)


def segment_distances(points_xy: np.ndarray, segments: Sequence[tuple[Point2D, Point2D]]) -> np.ndarray:
    """Distance of each point to the nearest segment (``inf`` without segments)."""
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if not segments:
        return np.full(len(pts), np.inf)
    seg = np.asarray(segments, dtype=np.float64)
    a = seg[:, 0][None, :, :]
    d = (seg[:, 1] - seg[:, 0])[None, :, :]
    p = pts[:, None, :]
    l2 = np.maximum((d**2).sum(-1), 1e-12)
    t = np.clip(((p - a) * d).sum(-1) / l2, 0.0, 1.0)
    closest = a + t[..., None] * d
    return np.sqrt(((p - closest) ** 2).sum(-1)).min(axis=1)
