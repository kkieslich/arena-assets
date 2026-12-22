"""The floor fix applied to a scanned world on disk."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import attrs
import yaml

from arena_assets.impl import collider
from arena_assets.impl.scan_floor.grow import BOUNDARY, FloorGrowth, grow_to_faces
from arena_assets.impl.scan_floor.mesh import WorldMesh
from arena_assets.impl.scan_floor.options import FloorOptions
from arena_assets.impl.splat_segment.scan import model_name_of, pose_matrix, read_scan_level
from arena_assets.impl.splat_segment.walls import Point2D, WallChain2D

SCAN_TAG = "kind::splat"
"""Annotation tag of a scan bundle (the scan's splat and its collider), as against objects carved out of it."""

_FLIGHT_KINDS = ("stairs", "escalator")


@attrs.frozen
class LevelFix:
    level: str
    growth: FloorGrowth
    walls_before: tuple[WallChain2D, ...]

    def summary(self) -> dict[str, Any]:
        dropped, added = self.growth.changed_walls(self.walls_before)
        return {
            "level": self.level,
            "floor_m2_before": round(float(self.growth.floor_before.area), 2),
            "floor_m2_after": round(float(self.growth.floor_after.area), 2),
            "zones_grown": {i: round(a, 2) for i, a in enumerate(self.growth.zone_added_m2) if a > 0},
            "walls_retraced": len(added),
            "walls_replaced": len(dropped),
            "posts_closed": self.growth.posts_closed,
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


def scan_collider(world_dir: Path, level_doc: Mapping[str, Any]) -> WorldMesh:
    """The colliders of the level's scan bundles (tagged ``kind::splat``) in the world frame, as one mesh."""
    meshes: list[WorldMesh] = []
    for entry in level_doc.get("objects") or []:
        model = model_name_of(entry)
        bundle = world_dir / "assets" / "Common" / "Object" / model
        annotation = bundle / "annotation.yaml"
        mesh_path = bundle / f"{model}{collider.SUFFIX}"
        if not (annotation.is_file() and mesh_path.is_file()):
            continue
        tags = (yaml.safe_load(annotation.read_text(encoding="utf-8")) or {}).get("tags") or []
        if SCAN_TAG in tags:
            meshes.append(WorldMesh.load(mesh_path, pose_matrix(object_pose(entry))))
    if not meshes:
        raise ValueError(f"level {level_doc.get('id')!r} has no scan bundle ({SCAN_TAG}) with a collider in {world_dir}")
    return WorldMesh.merged(meshes)


def _chain(wall: Mapping[str, Any]) -> WallChain2D:
    return WallChain2D(path=tuple((float(p[0]), float(p[1])) for p in wall.get("path") or []), closed=bool(wall.get("closed", False)), kind=str(wall.get("kind", BOUNDARY)))


def _zone_ring(zone: Mapping[str, Any]) -> list[Point2D]:
    pts = zone.get("polygon") or []
    if any(len(p) > 2 and float(p[2]) != 0.0 for p in pts):
        raise ValueError(f"zone {zone.get('name')!r} has floor corner heights; growing it would have to invent heights")
    return [(float(p[0]), float(p[1])) for p in pts]


def fix_level(world_dir: Path, world_doc: Mapping[str, Any], index: int, options: FloorOptions) -> LevelFix:
    """Grow level ``index``'s floor, zones and boundary walls in ``world_doc`` to its scan collider's faces (in place)."""
    raw = world_doc["levels"][index]
    level = read_scan_level(world_dir, world_doc, index)
    walls_doc: list[dict[str, Any]] = list(raw.get("walls") or [])
    chains = [_chain(w) for w in walls_doc]
    zones = [_zone_ring(z) for z in raw.get("zones") or []]
    flights = [fl.corners for fl in level.flights if fl.kind in _FLIGHT_KINDS]
    growth = grow_to_faces(zones, chains, scan_collider(world_dir, raw), flights=flights, options=options)

    for zone, ring, added in zip(raw.get("zones") or [], growth.zones, growth.zone_added_m2, strict=True):
        if added > 0:
            zone["polygon"] = [[round(x, 3), round(y, 3)] for x, y in ring]
    by_chain: dict[WallChain2D, dict[str, Any]] = {}
    for chain, wall in zip(chains, walls_doc, strict=True):
        by_chain.setdefault(chain, wall)
    raw["walls"] = [by_chain[w] if w in by_chain else {"closed": True, "kind": w.kind, "path": [[round(x, 3), round(y, 3)] for x, y in w.path]} for w in growth.walls]
    return LevelFix(level=str(raw.get("id")), growth=growth, walls_before=tuple(chains))


def fix_world(world_dir: Path, options: FloorOptions | None = None, levels: Sequence[str] | None = None) -> tuple[dict[str, Any], list[LevelFix]]:
    """``world_dir``'s world.yaml with the floor of each level (or of ``levels``) grown to the scan's faces."""
    options = options or FloorOptions()
    doc: dict[str, Any] = yaml.safe_load((world_dir / "world.yaml").read_text(encoding="utf-8"))
    fixes = [fix_level(world_dir, doc, i, options) for i, lv in enumerate(doc.get("levels") or []) if levels is None or str(lv.get("id")) in levels]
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

