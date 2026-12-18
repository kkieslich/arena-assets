"""Scan-agnostic VLM semantic grounding, Face.POS_Y walkable-floor orientation, and ASA-linted 3DGS object bundle emission."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import attrs
import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom

from arena_assets import semantic
from arena_assets.impl import ANNOTATION_NAME, Face, collider, collider_gen, converter
from arena_assets.impl.build.ObjectDatabaseBuilder import ObjectAnnotation
from arena_assets.impl.splat import ObjectCrop, SplatError, frame_splat
from arena_assets.impl.splat_segment.lifting import SegmentedObject3D
from arena_assets.impl.splat_segment.walls import Point2D, WallChain2D
from arena_assets.semantic.lint import lint_file
from arena_assets.semantic.taxonomy import Spec, load_spec
from arena_assets.utils.geom import BoundingBox
from arena_assets.utils.mesh_io import read_mesh


def asa_object_vocabulary(
    spec: Spec | None = None,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Load canonical object-class ASA facet values dynamically from ``asa.yaml``."""
    active = spec if spec is not None else load_spec()
    return (
        tuple(active.facets["kind"].values_for("object")),
        tuple(active.facets["domain"].values_for("object")),
        tuple(active.facets["mount"].values_for("object")),
        tuple(active.facets["hoi"].values_for("object")),
        tuple(active.facets["color"].values_for("object")),
        tuple(active.facets["material"].values_for("object")),
    )


(
    VALID_ASA_KINDS,
    VALID_ASA_DOMAINS,
    VALID_ASA_MOUNTS,
    VALID_ASA_HOI,
    VALID_ASA_COLORS,
    VALID_ASA_MATERIALS,
) = asa_object_vocabulary()

VALID_DEMAND_CLASSES: tuple[str, ...] = ("fountain", "counter", "desk", "chair", "bed", "gathering_area", "inert")

CEILING_COLUMN_MIN_SPAN_M = 0.40
"""A ceiling-reaching candidate at least this wide on both axes is a structural column unless its kind says otherwise."""
CEILING_REACH_KINDS: frozenset[str] = frozenset({"sign", "safety", "dispenser", "bin"})
"""Kinds that may stand directly under or against a ceiling-reaching column and are still objects."""

_KIND_TO_DEFAULT_DEMAND: dict[str, str] = {
    "dispenser": "fountain",
    "counter": "counter",
    "desk": "desk",
    "chair": "chair",
    "stool": "chair",
    "bed": "bed",
    "bench": "gathering_area",
    "sofa": "gathering_area",
}


@attrs.frozen
class GroundedSemantics:
    """Validated ASA semantic grounding and demand classification for a 3D Gaussian object cluster."""

    is_discrete_object: bool
    label: str
    desc: str
    asa_kind: str
    asa_domain: tuple[str, ...] = ("common",)
    asa_mount: str = "floor"
    asa_hoi: tuple[str, ...] = ()
    asa_color: tuple[str, ...] = ("gray",)
    asa_material: tuple[str, ...] = ("metal",)
    demand_class: str = "inert"
    demand_why: str = "discrete 3D facility fixture"


@attrs.frozen
class CarvedBundleResult:
    """Metadata returned after carving and ASA-linting one 3DGS object bundle."""

    model_name: str
    obj_name: str
    bundle_dir: Path
    kept_gaussians: int
    collider_file: str
    collider_triangles: int
    collider_mode: str
    tags: list[str]
    semantics: GroundedSemantics
    pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """World pose ``(x, y, z, yaw)`` of the bundle frame: the object centre on its floor, ``Face.POS_Y`` turned to free floor."""


VlmGroundingFn = Callable[[SegmentedObject3D, Sequence[np.ndarray]], GroundedSemantics | str]
FloorFreeFn = Callable[[float, float], bool]


def auto_brighten_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    """Lift dark under-lit 3DGS perspective crops smoothly via adaptive gamma without clipping well-lit crops."""
    arr = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    mean_lum = float(arr.mean())
    if mean_lum >= 0.38 or mean_lum < 1e-4:
        return np.asarray(rgb_u8, dtype=np.uint8)
    gamma = max(0.48, min(1.0, math.log(0.42) / math.log(max(0.06, mean_lum))))
    return np.clip((arr**gamma) * 255.0, 0.0, 255.0).astype(np.uint8)


def sanitize_slug(text: str, fallback: str = "object") -> str:
    """Normalize free-form VLM label text into a clean lowercase identifier slug."""
    slug = re.sub(r"[^a-z0-9_]+", "_", text.lower().strip())
    slug = re.sub(r"_+", "_", slug).strip("_")
    if not slug or slug[0].isdigit():
        slug = f"obj_{slug}" if slug else fallback
    return slug[:28]


def _strip_json_fence(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]
    return cleaned


def _filter_allowed(values: object, allowed: Sequence[str], default: tuple[str, ...], limit: int = 2) -> tuple[str, ...]:
    if isinstance(values, str):
        items = [values]
    elif isinstance(values, list | tuple):
        items = [str(v) for v in values]
    else:
        items = []
    allowed_set = set(allowed)
    picked: list[str] = []
    for item in items:
        tok = item.strip().lower()
        if "::" in tok:
            tok = tok.split("::", 1)[1]
        if tok in allowed_set and tok not in picked:
            picked.append(tok)
        if len(picked) >= limit:
            break
    return tuple(picked) if picked else default


def parse_vlm_grounding_json(
    raw_text: str,
    candidate: SegmentedObject3D,
    *,
    spec: Spec | None = None,
) -> GroundedSemantics:
    """Parse and deterministically normalize VLM JSON output against ``asa.yaml`` and 3D metric geometry."""
    kinds, domains, mounts, hois, colors, materials = asa_object_vocabulary(spec)

    payload_raw: object = json.loads(_strip_json_fence(raw_text))
    if not isinstance(payload_raw, dict):
        raise ValueError("VLM response must be a JSON object")
    payload: dict[str, object] = {str(k): v for k, v in payload_raw.items()}

    is_obj = bool(payload.get("is_discrete_object", False))
    label = sanitize_slug(str(payload.get("label", candidate.label)), fallback="fixture")
    desc = str(payload.get("desc", f"Segmented 3D {label.replace('_', ' ')}.")).strip() or f"Segmented 3D {label}."

    kind_raw = str(payload.get("asa_kind", "box")).strip().lower().removeprefix("kind::")
    asa_kind = kind_raw if kind_raw in kinds else "box"

    # Gaussians continue up to the ceiling over the footprint: a pillar, unless the object is thin or a kind that stands
    # against a pillar (a tall vending machine, a bin, a sign, a fire cabinet).
    if candidate.reaches_ceiling and min(candidate.width, candidate.depth) >= CEILING_COLUMN_MIN_SPAN_M and asa_kind not in CEILING_REACH_KINDS:
        return GroundedSemantics(
            is_discrete_object=False,
            label="structural_column",
            desc="Load-bearing floor-to-ceiling architectural column.",
            asa_kind="structure",
        )

    span_xy = max(candidate.width, candidate.depth)
    if asa_kind == "plant" and span_xy >= 1.25 and candidate.height <= 0.68:
        asa_kind = "bench"
        if "plant" in label:
            label = "bench"

    mount_raw = str(payload.get("asa_mount", "floor")).strip().lower().removeprefix("mount::")
    asa_mount = mount_raw if mount_raw in mounts else "floor"
    if candidate.z_min_rel >= 0.45 and asa_mount == "floor":
        asa_mount = "wall"

    asa_hoi = _filter_allowed(payload.get("asa_hoi"), hois, default=(), limit=2)
    if asa_kind in ("bench", "chair", "sofa", "stool") and "sit" not in asa_hoi:
        asa_hoi = ("sit", *asa_hoi)[:2]
    elif asa_kind in ("dispenser", "counter") and "touch" not in asa_hoi:
        asa_hoi = ("touch", *asa_hoi)[:2]
    elif asa_kind == "sign" and "see" not in asa_hoi:
        asa_hoi = ("see", *asa_hoi)[:2]

    asa_domain = _filter_allowed(payload.get("asa_domain"), domains, default=("common",), limit=2)
    asa_color = _filter_allowed(payload.get("asa_color"), colors, default=("gray",), limit=2)
    asa_material = _filter_allowed(payload.get("asa_material"), materials, default=("metal",), limit=2)

    demand_raw = str(payload.get("demand_class", "")).strip().lower()
    if asa_kind in ("plant", "bin", "sign", "barrier", "cabinet", "structure"):
        demand_class = "inert"
    elif asa_kind in _KIND_TO_DEFAULT_DEMAND:
        demand_class = _KIND_TO_DEFAULT_DEMAND[asa_kind]
    elif demand_raw in VALID_DEMAND_CLASSES:
        demand_class = demand_raw
    else:
        demand_class = "inert"

    why_raw = str(payload.get("demand_why", f"{asa_kind} fixture")).replace(":", " ").strip()
    demand_why = " ".join(why_raw.split()[:10]) or f"{asa_kind} fixture"

    return GroundedSemantics(
        is_discrete_object=is_obj,
        label=label,
        desc=desc,
        asa_kind=asa_kind,
        asa_domain=asa_domain,
        asa_mount=asa_mount,
        asa_hoi=asa_hoi,
        asa_color=asa_color,
        asa_material=asa_material,
        demand_class=demand_class,
        demand_why=demand_why,
    )


def build_asa_tags(semantics: GroundedSemantics) -> list[str]:
    """Assemble canonical ASA tags in ``facet::value`` order."""
    tags = [*(f"domain::{d}" for d in semantics.asa_domain), f"kind::{semantics.asa_kind}", f"mount::{semantics.asa_mount}"]
    tags.extend(f"hoi::{h}" for h in semantics.asa_hoi)
    tags.extend(f"color::{c}" for c in semantics.asa_color)
    tags.extend(f"material::{m}" for m in semantics.asa_material)
    return tags


def _ray_segment_hit_distance(
    origin: Point2D,
    direction: Point2D,
    seg_a: Point2D,
    seg_b: Point2D,
    max_dist: float,
) -> float | None:
    rx, ry = direction
    sx = seg_b[0] - seg_a[0]
    sy = seg_b[1] - seg_a[1]
    denom = rx * sy - ry * sx
    if abs(denom) <= 1e-12:
        return None
    qpx = seg_a[0] - origin[0]
    qpy = seg_a[1] - origin[1]
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if 0.0 <= t <= max_dist and -1e-7 <= u <= 1.0 + 1e-7:
        return t
    return None


def _ray_clearance_against_walls(
    origin: Point2D,
    direction: Point2D,
    segments: Sequence[tuple[Point2D, Point2D]],
    *,
    max_dist: float,
    is_free_fn: FloorFreeFn | None = None,
) -> float:
    best = max_dist
    ox, oy = origin
    dx, dy = direction
    for seg_a, seg_b in segments:
        if max(seg_a[0], seg_b[0]) < ox - max_dist or min(seg_a[0], seg_b[0]) > ox + max_dist:
            continue
        if max(seg_a[1], seg_b[1]) < oy - max_dist or min(seg_a[1], seg_b[1]) > oy + max_dist:
            continue
        hit = _ray_segment_hit_distance(origin, direction, seg_a, seg_b, best)
        if hit is not None and hit < best:
            best = hit
    if is_free_fn is not None:
        step = 0.15
        d = step
        while d <= best:
            if not is_free_fn(ox + d * dx, oy + d * dy):
                return max(0.0, d - 0.5 * step)
            d += step
    return best


def choose_free_floor_face_quadrant(
    cx: float,
    cy: float,
    width: float,
    depth: float,
    yaw: float,
    walls: Sequence[WallChain2D],
    *,
    is_free_fn: FloorFreeFn | None = None,
    max_probe_m: float = 1.6,
) -> int:
    """Choose quarter-turn ``k in {0, 1, 2, 3}`` maximizing walkable free floor along ``Face.POS_Y``."""
    local_segs: list[tuple[Point2D, Point2D]] = []
    reach = max(width, depth) + max_probe_m + 0.5
    for wall in walls:
        pts = wall.path
        if len(pts) < 2:
            continue
        n_pts = len(pts)
        seg_count = n_pts if wall.closed else n_pts - 1
        for idx in range(seg_count):
            a = pts[idx]
            b = pts[(idx + 1) % n_pts]
            if max(a[0], b[0]) < cx - reach or min(a[0], b[0]) > cx + reach:
                continue
            if max(a[1], b[1]) < cy - reach or min(a[1], b[1]) > cy + reach:
                continue
            local_segs.append((a, b))

    elongated = max(width, depth) / max(0.05, min(width, depth)) >= 1.25
    best_k = 0
    best_score = -1e9

    for k in range(4):
        theta = yaw + 0.5 * math.pi * k
        w_k, d_k = (width, depth) if (k % 2 == 0) else (depth, width)
        fx = -math.sin(theta)
        fy = math.cos(theta)
        front_origin: Point2D = (cx + (0.5 * d_k + 0.04) * fx, cy + (0.5 * d_k + 0.04) * fy)
        back_origin: Point2D = (cx - (0.5 * d_k + 0.04) * fx, cy - (0.5 * d_k + 0.04) * fy)

        front_clear = _ray_clearance_against_walls(
            front_origin,
            (fx, fy),
            local_segs,
            max_dist=max_probe_m,
            is_free_fn=is_free_fn,
        )
        back_clear = _ray_clearance_against_walls(
            back_origin,
            (-fx, -fy),
            local_segs,
            max_dist=0.80,
            is_free_fn=is_free_fn,
        )

        score = front_clear
        if front_clear >= 0.45 and back_clear < 0.45:
            score += 0.45 * (1.0 - back_clear / 0.45)
        if elongated and w_k >= d_k and front_clear >= 0.45:
            score += 0.35
        if k == 0:
            score += 0.02

        if score > best_score:
            best_score = score
            best_k = k

    return best_k


def orient_candidate_face_pos_y(
    candidate: SegmentedObject3D,
    walls: Sequence[WallChain2D],
    *,
    is_free_fn: FloorFreeFn | None = None,
    max_probe_m: float = 1.6,
) -> SegmentedObject3D:
    """Return a copy of ``candidate`` rotated by ``k * 90 deg`` so ``Face.POS_Y`` points into walkable floor."""
    k = choose_free_floor_face_quadrant(
        candidate.cx,
        candidate.cy,
        candidate.width,
        candidate.depth,
        candidate.yaw,
        walls,
        is_free_fn=is_free_fn,
        max_probe_m=max_probe_m,
    )
    if k == 0:
        return candidate
    theta = candidate.yaw + 0.5 * math.pi * k
    wrapped_yaw = math.atan2(math.sin(theta), math.cos(theta))
    w_k, d_k = (candidate.width, candidate.depth) if (k % 2 == 0) else (candidate.depth, candidate.width)
    return attrs.evolve(candidate, width=w_k, depth=d_k, yaw=wrapped_yaw)


def _unlink_file_if_hardlinked(path: Path) -> None:
    if path.is_file() and not path.is_symlink() and os.stat(path).st_nlink > 1:
        tmp = path.with_name(f".{path.name}.unlink_tmp")
        shutil.copy2(path, tmp)
        os.replace(tmp, path)


def rotate_carved_bundle_quadrant(
    bundle_dir: Path,
    model_name: str,
    quarter_turns: int,
) -> float:
    """Rotate an existing carved bundle in-place by ``-quarter_turns * 90 deg`` and return the ``+yaw`` delta."""
    k = quarter_turns % 4
    if k == 0:
        return 0.0

    for item in bundle_dir.rglob("*"):
        _unlink_file_if_hardlinked(item)

    alpha = -0.5 * math.pi * k
    c_val = float(round(math.cos(alpha)))
    s_val = float(round(math.sin(alpha)))
    rot4 = np.array(
        [
            [c_val, -s_val, 0.0, 0.0],
            [s_val, c_val, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    usda_path = bundle_dir / f"{model_name}.usda"
    if usda_path.is_file():
        stage = Usd.Stage.Open(str(usda_path))
        splat_prim = stage.GetPrimAtPath(f"/{model_name}/splat")
        if splat_prim.IsValid():
            xf = UsdGeom.Xformable(splat_prim)
            ops = xf.GetOrderedXformOps()
            if ops:
                m_old = np.asarray(ops[0].Get(), dtype=np.float64).T
                m_new = rot4 @ m_old
                _ = ops[0].Set(Gf.Matrix4d(m_new.T.tolist()))
            else:
                _ = xf.AddTransformOp().Set(Gf.Matrix4d(rot4.T.tolist()))
        stage.GetRootLayer().Save()

    col_path = bundle_dir / f"{model_name}{collider.SUFFIX}"
    if col_path.is_file():
        pts, tris = read_mesh(col_path)
        pts_rot = pts @ rot4[:3, :3].T
        if (bundle_dir / f"{model_name}.sdf").exists():
            collider.collision_only_sdf(bundle_dir, model_name)
        collider.bake(bundle_dir, model_name, pts_rot, tris)

    ann_path = bundle_dir / ANNOTATION_NAME
    if ann_path.is_file():
        ann_raw = yaml.safe_load(ann_path.read_text(encoding="utf-8"))
        if isinstance(ann_raw, dict) and isinstance(ann_raw.get("bounding_box"), list):
            bb = ann_raw["bounding_box"]
            x0, x1 = float(bb[0][0]), float(bb[0][1])
            y0, y1 = float(bb[1][0]), float(bb[1][1])
            corners = ((x0, y0), (x0, y1), (x1, y0), (x1, y1))
            xs = [c_val * x - s_val * y for x, y in corners]
            ys = [s_val * x + c_val * y for x, y in corners]
            new_bb = BoundingBox(((min(xs), max(xs)), (min(ys), max(ys)), (float(bb[2][0]), float(bb[2][1])))).round()
            ann_raw["bounding_box"] = [[float(lo), float(hi)] for lo, hi in new_bb]
            ann_path.write_text(yaml.safe_dump(ann_raw, sort_keys=False), encoding="utf-8")

    return 0.5 * math.pi * k


def world_to_bundle_transform(cx: float, cy: float, z_floor: float, yaw: float) -> np.ndarray:
    """Rigid 4x4 ``to_target`` transform mapping world-frame Gaussians into object-centered bundle frame (``z=0`` at floor)."""
    cy_cos, sy_sin = math.cos(yaw), math.sin(yaw)
    rot = np.array(
        [
            [cy_cos, sy_sin, 0.0],
            [-sy_sin, cy_cos, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    center = np.array([cx, cy, z_floor], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = -(rot @ center)
    return mat


def _box_collider_mesh(width: float, depth: float, height: float, floor: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Watertight 12-triangle oriented box collider mesh in bundle coordinates."""
    hx, hy = max(0.05, width * 0.5), max(0.05, depth * 0.5)
    z0, z1 = floor, max(floor + 0.08, height)
    verts = np.array(
        [
            [-hx, -hy, z0],
            [hx, -hy, z0],
            [hx, hy, z0],
            [-hx, hy, z0],
            [-hx, -hy, z1],
            [hx, -hy, z1],
            [hx, hy, z1],
            [-hx, hy, z1],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, tris


def carve_and_annotate_splat_object(
    source_usd: Path,
    assets_object_root: Path,
    candidate: SegmentedObject3D,
    semantics: GroundedSemantics,
    *,
    index: int = 1,
    source_collider_mesh: Path | None = None,
    world_T_source: np.ndarray | None = None,
    walls: Sequence[WallChain2D] = (),
    is_free_fn: FloorFreeFn | None = None,
    floor_margin_m: float = 0.02,
    max_scale: float = 0.35,
    min_opacity: float = 0.05,
) -> CarvedBundleResult:
    """Carve a discrete 3DGS object bundle via ``frame_splat``, orient ``Face.POS_Y`` into free floor, and verify 0 ASA lint findings."""
    oriented = orient_candidate_face_pos_y(candidate, walls, is_free_fn=is_free_fn) if walls else candidate
    slug = sanitize_slug(semantics.label)
    model_name = f"{slug}_{index:03d}"
    bundle_dir = assets_object_root / model_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    bundle_T_world = world_to_bundle_transform(oriented.cx, oriented.cy, oriented.z_floor, oriented.yaw)
    to_target = bundle_T_world @ np.asarray(world_T_source, dtype=np.float64) if world_T_source is not None else bundle_T_world
    crop = ObjectCrop(
        width=max(0.16, oriented.width),
        depth=max(0.16, oriented.depth),
        height=max(0.16, oriented.height, oriented.z_max_rel),
        floor=floor_margin_m,
    )

    collider_mode = "sliced_scan_mesh"
    col_mesh = source_collider_mesh if (source_collider_mesh is not None and source_collider_mesh.is_file()) else None
    try:
        sb = frame_splat(
            source=source_usd,
            out_dir=bundle_dir,
            name=model_name,
            to_target=to_target,
            crop=crop,
            drops=[],
            max_scale=max_scale,
            min_opacity=min_opacity,
            collider_mesh=col_mesh,
        )
        col_file = sb.collider or f"{model_name}{collider.SUFFIX}"
        col_tris = int(sb.collider_kept or 0)
        if col_mesh is None:
            verts, tris = _box_collider_mesh(crop.width, crop.depth, crop.height, floor=floor_margin_m)
            collider.collision_only_sdf(bundle_dir, model_name)
            collider.bake(bundle_dir, model_name, verts, tris)
            col_file = f"{model_name}{collider.SUFFIX}"
            col_tris = int(len(tris))
            collider_mode = "oriented_box_collider"
    except SplatError as err:
        if "keeps 0 of" in str(err) and "collider triangles" in str(err):
            sb = frame_splat(
                source=source_usd,
                out_dir=bundle_dir,
                name=model_name,
                to_target=to_target,
                crop=crop,
                drops=[],
                max_scale=max_scale,
                min_opacity=min_opacity,
                collider_mesh=None,
            )
            try:
                cg_res = collider_gen.generate(bundle_dir)
                collider_gen.attach_points(bundle_dir, cg_res.points, cg_res.triangles, cg_res.source)
                col_file = f"{model_name}{collider.SUFFIX}"
                col_tris = int(len(cg_res.triangles))
                collider_mode = "collider_gen_tsdf"
            except Exception:
                verts, tris = _box_collider_mesh(crop.width, crop.depth, crop.height, floor=floor_margin_m)
                collider.collision_only_sdf(bundle_dir, model_name)
                collider.bake(bundle_dir, model_name, verts, tris)
                col_file = f"{model_name}{collider.SUFFIX}"
                col_tris = int(len(tris))
                collider_mode = "oriented_box_collider"
        else:
            raise

    tags = build_asa_tags(semantics)
    ann = ObjectAnnotation(
        name=model_name,
        path=f"Object/{model_name}",
        desc=semantics.desc,
        tags=tags,
        asa=semantic.CURRENT_ASA,
        bounding_box=crop.bundle_bounding_box.round(),
        face=Face.POS_Y,
        collider=col_file,
    )
    ann_path = bundle_dir / ANNOTATION_NAME
    ann_dict = {**converter.unstructure(ann), "source": source_usd.name}
    ann_path.write_text(yaml.safe_dump(ann_dict, sort_keys=False), encoding="utf-8")

    findings = lint_file(ann_path, load_spec())
    if findings:
        raise RuntimeError(f"ASA lint findings on {ann_path}: {findings}")

    return CarvedBundleResult(
        model_name=model_name,
        obj_name=model_name,
        bundle_dir=bundle_dir,
        kept_gaussians=int(sb.kept),
        collider_file=col_file,
        collider_triangles=col_tris,
        collider_mode=collider_mode,
        tags=tags,
        semantics=semantics,
        pose=(float(oriented.cx), float(oriented.cy), float(oriented.z_floor), float(oriented.yaw)),
    )
