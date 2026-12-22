"""The floor fix applied to a scanned world on disk."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import attrs
import numpy as np
import shapely
import shapely.affinity
import yaml
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from arena_assets.impl import collider
from arena_assets.impl.collider_gen import gaussians
from arena_assets.impl.scan_floor.grow import BOUNDARY, FloorGrowth, grow_to_faces
from arena_assets.impl.scan_floor.mesh import WorldMesh
from arena_assets.impl.scan_floor.options import FloorOptions
from arena_assets.impl.scan_floor.steps import cut_flights, find_flights, flat_floor_points
from arena_assets.impl.splat_segment.scan import model_name_of, pose_matrix, read_scan_level
from arena_assets.impl.splat_segment.walls import Point2D, WallChain2D

SCAN_TAG = "kind::splat"
"""Annotation tag of a scan bundle (the scan's splat and its collider), as against objects carved out of it."""
FLOOR_MOUNT = "mount::floor"
"""Annotation tag of an object standing on the floor."""

_FLIGHT_KINDS = ("stairs", "escalator")


@attrs.frozen
class LevelFix:
    level: str
    growth: FloorGrowth
    walls_before: tuple[WallChain2D, ...]
    steps: tuple[dict[str, Any], ...] = ()
    """The stairs entries written for the steps robots cannot take."""
    slopes: tuple[dict[str, Any], ...] = ()
    """Height changes found no steeper than ``ramp_slope``: they stay floor."""
    floor_after: BaseGeometry | None = None
    """The floor with the flights cut out (when there are any)."""

    def summary(self) -> dict[str, Any]:
        dropped, added = self.growth.changed_walls(self.walls_before)
        floor = self.floor_after if self.floor_after is not None else self.growth.floor_after
        return {
            "level": self.level,
            "floor_m2_before": round(float(self.growth.floor_before.area), 2),
            "floor_m2_grown": round(float(self.growth.floor_after.area), 2),
            "floor_m2_after": round(float(floor.area), 2),
            "zones_grown": {i: round(a, 2) for i, a in enumerate(self.growth.zone_added_m2) if a > 0},
            "walls_retraced": len(added),
            "walls_replaced": len(dropped),
            "posts_closed": self.growth.posts_closed,
            "steps": list(self.steps),
            "slopes": list(self.slopes),
        }


def object_pose(entry: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """``(x, y, z, yaw)`` of a world.yaml object; a pose with roll or pitch is refused (a scan stands upright)."""
    raw = entry.get("pose", ())
    if isinstance(raw, Mapping):
        if float(raw.get("roll", 0.0)) or float(raw.get("pitch", 0.0)):
            raise ValueError(f"object {entry.get('name')!r} is tilted")
        return float(raw.get("x", 0.0)), float(raw.get("y", 0.0)), float(raw.get("z", 0.0)), float(raw.get("yaw", 0.0))
    values = [float(v) for v in raw]
    if len(values) == 2:
        return values[0], values[1], 0.0, 0.0
    if len(values) == 3:
        return values[0], values[1], 0.0, values[2]
    if len(values) == 4:
        return values[0], values[1], values[2], values[3]
    if len(values) == 6:
        if values[3] or values[4]:
            raise ValueError(f"object {entry.get('name')!r} is tilted")
        return values[0], values[1], values[2], values[5]
    raise ValueError(f"object {entry.get('name')!r} has a pose of {len(values)} values")


def _annotation(world_dir: Path, entry: Mapping[str, Any]) -> tuple[Path, dict[str, Any]] | None:
    """The object's own bundle in the world and its annotation, if it has one."""
    bundle = world_dir / "assets" / "Common" / "Object" / model_name_of(entry)
    path = bundle / "annotation.yaml"
    if not path.is_file():
        return None
    return bundle, yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def scan_collider(world_dir: Path, level_doc: Mapping[str, Any]) -> WorldMesh:
    """The colliders of the level's scan bundles (tagged ``kind::splat``) in the world frame, as one mesh."""
    meshes: list[WorldMesh] = []
    for entry in level_doc.get("objects") or []:
        found = _annotation(world_dir, entry)
        if found is None:
            continue
        bundle, annotation = found
        mesh_path = bundle / f"{model_name_of(entry)}{collider.SUFFIX}"
        if SCAN_TAG in (annotation.get("tags") or []) and mesh_path.is_file():
            meshes.append(WorldMesh.load(mesh_path, pose_matrix(object_pose(entry))))
    if not meshes:
        raise ValueError(f"level {level_doc.get('id')!r} has no scan bundle ({SCAN_TAG}) with a collider in {world_dir}")
    return WorldMesh.merged(meshes)


def carved_footprints(world_dir: Path, level_doc: Mapping[str, Any]) -> BaseGeometry:
    """Footprints of the level's objects carved out of the scan that stand on the floor (``mount::floor``): their
    annotation's bounding box at their pose. The floor goes on under them."""
    boxes: list[BaseGeometry] = []
    for entry in level_doc.get("objects") or []:
        found = _annotation(world_dir, entry)
        if found is None:
            continue
        annotation = found[1]
        tags = annotation.get("tags") or []
        box = annotation.get("bounding_box")
        if SCAN_TAG in tags or FLOOR_MOUNT not in tags or not box:
            continue
        x, y, _, yaw = object_pose(entry)
        rect = shapely.box(float(box[0][0]), float(box[1][0]), float(box[0][1]), float(box[1][1]))
        boxes.append(shapely.affinity.translate(shapely.affinity.rotate(rect, yaw, origin=(0.0, 0.0), use_radians=True), x, y))
    return shapely.union_all(boxes) if boxes else shapely.Polygon()


def _chain(wall: Mapping[str, Any]) -> WallChain2D:
    return WallChain2D(path=tuple((float(p[0]), float(p[1])) for p in wall.get("path") or []), closed=bool(wall.get("closed", False)), kind=str(wall.get("kind", BOUNDARY)))


def _zone_ring(zone: Mapping[str, Any]) -> list[Point2D]:
    pts = zone.get("polygon") or []
    if any(len(p) > 2 and float(p[2]) != 0.0 for p in pts):
        raise ValueError(f"zone {zone.get('name')!r} has floor corner heights; growing it would have to invent heights")
    return [(float(p[0]), float(p[1])) for p in pts]


def scan_floor_points(world_dir: Path, level_doc: Mapping[str, Any], options: FloorOptions) -> NDArray[np.float32]:
    """The flat floor Gaussians (``flat_floor_points``) of the level's scan bundles, in the level frame."""
    parts: list[NDArray[np.float32]] = []
    for entry in level_doc.get("objects") or []:
        found = _annotation(world_dir, entry)
        if found is None or SCAN_TAG not in (found[1].get("tags") or []):
            continue
        splat = gaussians.load(found[0], model_name_of(entry), with_rgb=False)
        pose = pose_matrix(object_pose(entry))
        linear, shift = pose[:3, :3], pose[:3, 3]
        points = flat_floor_points(splat.means @ linear.T + shift, linear @ splat.covariances @ linear.T, splat.opacities, options)
        parts.append(points)
    return np.concatenate(parts) if parts else np.zeros((0, 3), dtype=np.float32)


def fix_level(world_dir: Path, world_doc: Mapping[str, Any], index: int, options: FloorOptions, *, steps: bool = True) -> LevelFix:
    """Grow level ``index``'s floor, zones and boundary walls in ``world_doc`` to its scan collider's faces, and with
    ``steps`` cut the steps and slopes steeper than ``ramp_slope`` the scan's splat shows out of them, as stairs robots
    cannot take (in place). Nothing is looked for at the world's stairs and escalators."""
    raw = world_doc["levels"][index]
    level_id = str(raw.get("id"))
    level = read_scan_level(world_dir, world_doc, index)
    walls_doc: list[dict[str, Any]] = list(raw.get("walls") or [])
    chains = [_chain(w) for w in walls_doc]
    zones_doc: list[dict[str, Any]] = list(raw.get("zones") or [])
    zones = [_zone_ring(z) for z in zones_doc]
    existing = [fl.corners for fl in level.flights if fl.kind in _FLIGHT_KINDS]
    mesh = scan_collider(world_dir, raw)
    growth = grow_to_faces(zones, chains, mesh, flights=existing, carved=carved_footprints(world_dir, raw), options=options)

    pieces: list[tuple[int, tuple[Point2D, ...]]] = [(i, ring) for i, ring in enumerate(growth.zones)]
    walls = growth.walls
    changed = {i for i, a in enumerate(growth.zone_added_m2) if a > 0}
    written: list[dict[str, Any]] = []
    slopes: list[dict[str, Any]] = []
    floor_after: BaseGeometry | None = None
    if steps:
        avoid = shapely.union_all([shapely.Polygon(fl.corners) for fl in level.flights if fl.kind in _FLIGHT_KINDS and len(fl.corners) >= 3])
        found = find_flights(scan_floor_points(world_dir, raw, options), growth.floor_after, mesh, options, avoid=avoid)
        slopes = [f.summary() for f in found if f.is_ramp(options)]
        closed = [f for f in found if not f.is_ramp(options)]
        if closed:
            cut = cut_flights(growth.zones, growth.walls, closed, options)
            pieces, walls, floor_after = list(cut.zones), cut.walls, cut.floor
            changed |= {i for i, ring in pieces if ring != growth.zones[i]} | (set(range(len(zones))) - {i for i, _ in pieces})
            taken = {str(e.get("name")) for lv in world_doc["levels"] for key in ("stairs", "escalators", "ramps") for e in lv.get(key) or []}
            for n, flight in enumerate(closed):
                name = next(f"step_{level_id}_{k}" for k in range(n, n + len(taken) + 1) if f"step_{level_id}_{k}" not in taken)
                taken.add(name)
                entry = flight.entry(name, level_id)
                raw.setdefault("stairs", []).append(entry)
                written.append(entry)

    zones_out: list[dict[str, Any]] = []
    seen: dict[int, int] = {}
    for i, ring in pieces:
        k = seen.get(i, 0)
        seen[i] = k + 1
        zone = zones_doc[i] if k == 0 else {**zones_doc[i], "name": f"{zones_doc[i].get('name', i)}_{k + 1}"}
        if i in changed:
            zone["polygon"] = [[round(x, 3), round(y, 3)] for x, y in ring]
        zones_out.append(zone)
    raw["zones"] = zones_out
    by_chain: dict[WallChain2D, dict[str, Any]] = {}
    for chain, wall in zip(chains, walls_doc, strict=True):
        by_chain.setdefault(chain, wall)
    raw["walls"] = [by_chain[w] if w in by_chain else {"closed": True, "kind": w.kind, "path": [[round(x, 3), round(y, 3)] for x, y in w.path]} for w in walls]
    return LevelFix(level=level_id, growth=growth, walls_before=tuple(chains), steps=tuple(written), slopes=tuple(slopes), floor_after=floor_after)


def fix_world(world_dir: Path, options: FloorOptions | None = None, levels: Sequence[str] | None = None, *, steps: bool = True) -> tuple[dict[str, Any], list[LevelFix]]:
    """``world_dir``'s world.yaml with the floor of each level (or of ``levels``) grown to the scan's faces, and with
    ``steps`` its steps cut out (``fix_level``)."""
    options = options or FloorOptions()
    doc: dict[str, Any] = yaml.safe_load((world_dir / "world.yaml").read_text(encoding="utf-8"))
    fixes = [fix_level(world_dir, doc, i, options, steps=steps) for i, lv in enumerate(doc.get("levels") or []) if levels is None or str(lv.get("id")) in levels]
    return doc, fixes


def stage_world(src: Path, dst: Path) -> None:
    """A copy of the world at ``dst``: its assets hard-linked (the fix never writes them), every other file copied."""
    if dst.exists():
        raise FileExistsError(f"{dst} exists")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("assets"))
    if (src / "assets").is_dir():
        shutil.copytree(src / "assets", dst / "assets", copy_function=os.link)


def write_world_yaml(world_dir: Path, doc: Mapping[str, Any]) -> None:
    """Write world.yaml through a new file, so a hard-linked original is never changed."""
    tmp = world_dir / "world.yaml.tmp"
    tmp.write_text(yaml.safe_dump(dict(doc), sort_keys=False), encoding="utf-8")
    tmp.replace(world_dir / "world.yaml")
