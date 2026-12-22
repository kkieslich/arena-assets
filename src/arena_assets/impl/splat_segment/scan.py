"""Read a 3DGS scan bundle for detection: one level's floor, walls, and flights as Arena loads them, the scan splat in the world frame, and top-down rasters of them.

The level geometry comes from ``arena_simulation_setup``'s ``WorldView``, so walls include stair and escalator sides
and zone outlines, cut open at doors, exactly as the simulator builds them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from arena_assets.impl import collider
from arena_assets.impl.collider_gen import gaussians as cg_gaussians
from arena_assets.impl.collider_gen.gaussians import GaussianSet
from arena_assets.impl.splat_segment.walls import Point2D, WallChain2D
from arena_assets.utils.mesh_io import read_mesh

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

STEEP_RAMP_GRADE = 0.12
"""A ramp steeper than this (rise over length) carries no tactile strip."""

_FLIGHT_KEYS = ("ramps", "stairs", "escalators")


@dataclass(frozen=True)
class Flight:
    """Footprint of one stair, escalator, or ramp half on the level."""

    name: str
    kind: str
    corners: tuple[Point2D, ...]
    length: float
    rise: float

    @property
    def steep(self) -> bool:
        """Stairs and escalators always, ramps above ``STEEP_RAMP_GRADE``."""
        if self.kind in ("stairs", "escalator"):
            return True
        return self.kind == "ramp" and self.length > 0.0 and self.rise / self.length > STEEP_RAMP_GRADE


@dataclass(frozen=True)
class ScanLevel:
    """The parts of one level that detection needs."""

    zones: tuple[tuple[Point2D, ...], ...]
    walls: tuple[WallChain2D, ...]
    """The level's authored wall paths."""
    all_walls: tuple[tuple[Point2D, Point2D], ...]
    """Every wall segment the simulator builds: paths, stair sides, and zone outlines, cut open at doors."""
    flights: tuple[Flight, ...]
    objects: tuple[dict[str, Any], ...]
    extent: tuple[float, float, float, float]
    """``(x0, y0, x1, y1)`` of the zones and the flights with their landings."""

    def bounds(self) -> tuple[float, float, float, float]:
        return self.extent

    def wall_segments(self) -> list[tuple[Point2D, Point2D]]:
        return list(self.all_walls)

    def floor(self) -> BaseGeometry:
        """Union of the zones."""
        import shapely

        return shapely.union_all([shapely.Polygon(ring).buffer(0) for ring in self.zones]) if self.zones else shapely.Polygon()

    def _walls_union(self) -> BaseGeometry:
        import shapely

        lines = [shapely.LineString([a, b]) for a, b in self.all_walls]
        return shapely.union_all(lines) if lines else shapely.GeometryCollection()

    def _flights_union(self, keep: Iterable[Flight], grow_m: float) -> BaseGeometry | None:
        import shapely

        polys = [shapely.Polygon(fl.corners).buffer(grow_m) for fl in keep if len(fl.corners) >= 3]
        return shapely.union_all(polys) if polys else None

    def tactile_floor(self, *, wall_margin_m: float = 0.24, flight_margin_m: float = 0.15) -> BaseGeometry:
        """The zones away from walls and steep flights: where a tactile strip can run."""
        floor = self.floor()
        walls = self._walls_union()
        if not walls.is_empty:
            floor = floor.difference(walls.buffer(wall_margin_m))
        flights = self._flights_union((fl for fl in self.flights if fl.steep), flight_margin_m)
        return floor if flights is None else floor.difference(flights)

    def walkway(self, *, wall_clearance_m: float = 0.85, flight_clearance_m: float = 0.5) -> BaseGeometry:
        """The zones clear of walls and of stairs and escalators: where a virtual camera stands."""
        floor = self.floor()
        walls = self._walls_union()
        free = floor.difference(walls.buffer(wall_clearance_m))
        flights = self._flights_union((fl for fl in self.flights if fl.kind in ("stairs", "escalator")), flight_clearance_m)
        if flights is not None:
            free = free.difference(flights)
        if free.is_empty:
            free = floor.difference(walls.buffer(0.45))
        return free

    def long_walls(self, min_span_m: float = 4.5) -> BaseGeometry:
        """Connected wall chains whose extent reaches ``min_span_m``: the building shell rather than a furniture outline."""
        import shapely

        walls = self._walls_union()
        if walls.is_empty:
            return walls
        merged = shapely.line_merge(walls)
        parts = [g for g in getattr(merged, "geoms", [merged]) if not g.is_empty and math.hypot(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) >= min_span_m]
        return shapely.union_all(parts) if parts else shapely.GeometryCollection()


def _xy(raw: object) -> Point2D | None:
    if isinstance(raw, Mapping):
        return (float(raw.get("x", 0.0)), float(raw.get("y", 0.0)))
    if isinstance(raw, list | tuple) and len(raw) >= 2:
        return (float(raw[0]), float(raw[1]))
    return None


def _maps(raw: object) -> list[Mapping[str, Any]]:
    return [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []


def _flight_box(raw: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    """Axis-aligned box of an authored flight from its mouth, length plus landing, and width."""
    mouth = _xy(raw.get("mouth"))
    size = raw.get("size")
    if mouth is None or not isinstance(size, list | tuple) or len(size) < 2:
        return None
    length = float(size[0]) + float(raw.get("landing_length") or 0.0)
    half = 0.5 * float(size[1])
    mx, my = mouth
    boxes = {"-y": (mx - half, my, mx + half, my + length), "+y": (mx - half, my - length, mx + half, my), "-x": (mx, my - half, mx + length, my + half), "+x": (mx - length, my - half, mx, my + half)}
    return boxes.get(str(raw.get("mouth_side") or ""))


def read_scan_level(world_dir: Path, world_doc: Mapping[str, Any], level_index: int = 0) -> ScanLevel:
    """Level ``level_index`` of the world at ``world_dir``: its geometry as Arena loads it, its authored walls and objects from ``world_doc``."""
    try:
        from arena_simulation_setup.tree.World import WorldView
    except ImportError as exc:
        raise ImportError("reading a scan level needs arena_simulation_setup (the Arena workspace)") from exc

    levels = world_doc.get("levels")
    if not isinstance(levels, list) or len(levels) <= level_index or not isinstance(levels[level_index], Mapping):
        raise ValueError(f"world.yaml has no level {level_index}")
    raw: Mapping[str, Any] = levels[level_index]
    world = WorldView(world_dir).load()
    loaded = list(world.levels.values())
    if len(loaded) != len(levels):
        raise ValueError(f"world.yaml lists {len(levels)} levels, Arena loads {len(loaded)}")
    lv = loaded[level_index]

    zones = tuple(tuple((float(p.x), float(p.y)) for p in z.polygon) for z in lv.zones if len(z.polygon) >= 3)
    all_walls = tuple(((float(w.start.x), float(w.start.y)), (float(w.end.x), float(w.end.y))) for w in lv.all_walls)
    flights = tuple(Flight(name=st.name, kind=str(st.kind), corners=tuple((float(c.x), float(c.y)) for c in st.corners()), length=float(st.length), rise=float(st.rise)) for st in lv.stairs)

    walls: list[WallChain2D] = []
    for wall in _maps(raw.get("walls")):
        path = tuple(p for p in (_xy(q) for q in wall.get("path") or []) if p is not None)
        if len(path) >= 2:
            walls.append(WallChain2D(path=path, closed=bool(wall.get("closed", False)), kind=str(wall.get("kind", "scan_boundary"))))

    boxes = [b for key in _FLIGHT_KEYS for b in (_flight_box(f) for f in _maps(raw.get(key))) if b is not None]
    pts = [p for ring in zones for p in ring] + [(b[0], b[1]) for b in boxes] + [(b[2], b[3]) for b in boxes]
    if not pts:
        pts = [p for seg in all_walls for p in seg]
    if not pts:
        raise ValueError("level has neither zones nor walls to bound the scan")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    objects = tuple(dict(o) for o in _maps(raw.get("objects")))
    return ScanLevel(zones=zones, walls=tuple(walls), all_walls=all_walls, flights=flights, objects=objects, extent=(min(xs), min(ys), max(xs), max(ys)))


def unresolved_wall_kinds(world_dir: Path, level_index: int = 0) -> dict[str, str]:
    """Wall kinds of the level that Arena cannot resolve for this world (its own ``assets/Common/Wall`` first), with the reason.

    The simulator logs an error per wall segment of such a kind and builds a default wall instead.
    """
    from arena_simulation_setup.tree.Wall import WallIdentifier
    from arena_simulation_setup.tree.World import WorldView
    from arena_simulation_setup.tree.World.view import world_assets

    view = WorldView(world_dir)
    world = view.load()
    lv = list(world.levels.values())[level_index]
    missing: dict[str, str] = {}
    with world_assets(view, world):
        for kind in sorted({w.kind for w in lv.all_walls if w.kind}):
            try:
                WallIdentifier(kind).resolve_sync()
            except Exception as exc:  # noqa: BLE001 - any failure is what the simulator reports per wall
                missing[kind] = f"{type(exc).__name__}: {exc}"
    return missing


def model_name_of(entry: Mapping[str, Any]) -> str:
    """Bundle directory name of a ``world.yaml`` object's model (``Common/Object/foo`` and ``foo`` both name ``foo``)."""
    return str(entry.get("model", "")).split("/")[-1]


def find_scan_object(level: ScanLevel, assets_object_root: Path, name: str | None = None) -> dict[str, Any]:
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

    def fill(self, geom: BaseGeometry) -> np.ndarray:
        """``geom``'s polygons filled into an H x W bool image (vertices rounded to the nearest pixel corner)."""
        import cv2
        import shapely

        mask = np.zeros((self.height, self.width), dtype=np.uint8)

        def ring_px(coords: Sequence[tuple[float, ...]]) -> np.ndarray:
            return np.array([[int(round((c[0] - self.x0) / self.res)), int(round((self.y_top - c[1]) / self.res))] for c in coords], dtype=np.int32)

        for poly in getattr(geom, "geoms", [geom]):
            if isinstance(poly, shapely.Polygon) and not poly.is_empty:
                cv2.fillPoly(mask, [ring_px(list(poly.exterior.coords))], (255,))
                for hole in poly.interiors:
                    cv2.fillPoly(mask, [ring_px(list(hole.coords))], (0,))
        return mask > 0


def tactile_search_mask(level: ScanLevel, raster: Raster, alpha: np.ndarray, *, wall_margin_m: float = 0.24, flight_margin_m: float = 0.15, edge_px: int = 25) -> np.ndarray:
    """Where to search tactile strips: ``level.tactile_floor`` on solid scan, the alpha edge eroded by an ``edge_px`` disc so ragged scan fringes never read as ribs."""
    import cv2

    solid = cv2.erode((np.asarray(alpha) > 140).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_px, edge_px))) > 0
    return raster.fill(level.tactile_floor(wall_margin_m=wall_margin_m, flight_margin_m=flight_margin_m)) & solid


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
