"""Scan-agnostic VLM semantic grounding, adaptive dark-crop brightening, and ASA-linted 3DGS object bundle emission."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import attrs
import numpy as np
import yaml

from arena_assets import semantic
from arena_assets.impl import ANNOTATION_NAME, Face, collider, collider_gen, converter
from arena_assets.impl.build.ObjectDatabaseBuilder import ObjectAnnotation
from arena_assets.impl.splat import ObjectCrop, SplatError, frame_splat
from arena_assets.impl.splat_segment.lifting import SegmentedObject3D
from arena_assets.semantic.lint import lint_file
from arena_assets.semantic.taxonomy import load_spec

VALID_ASA_KINDS: tuple[str, ...] = (
    "appliance",
    "bag",
    "barrier",
    "bed",
    "bench",
    "bin",
    "box",
    "cabinet",
    "cart",
    "chair",
    "container",
    "counter",
    "curtain",
    "decor",
    "desk",
    "dispenser",
    "equipment",
    "lamp",
    "mirror",
    "plant",
    "safety",
    "sanitary",
    "shelf",
    "sign",
    "sofa",
    "stool",
    "structure",
    "table",
)
VALID_ASA_DOMAINS: tuple[str, ...] = ("common", "hospital", "office", "residential", "warehouse")
VALID_ASA_MOUNTS: tuple[str, ...] = ("floor", "wall", "surface", "ceiling")
VALID_ASA_HOI: tuple[str, ...] = ("sit", "touch", "see", "lie")
VALID_ASA_COLORS: tuple[str, ...] = (
    "beige",
    "black",
    "blue",
    "bronze",
    "brown",
    "copper",
    "cream",
    "gold",
    "gray",
    "green",
    "metallic",
    "natural",
    "orange",
    "red",
    "silver",
    "tan",
    "transparent",
    "white",
    "yellow",
)
VALID_ASA_MATERIALS: tuple[str, ...] = (
    "canvas",
    "ceramic",
    "fabric",
    "glass",
    "leather",
    "metal",
    "plastic",
    "porcelain",
    "steel",
    "stone",
    "wood",
)
VALID_DEMAND_CLASSES: tuple[str, ...] = ("fountain", "counter", "desk", "chair", "bed", "gathering_area", "inert")

_KIND_TO_DEFAULT_DEMAND: dict[str, str] = {
    "dispenser": "fountain",
    "counter": "counter",
    "desk": "desk",
    "table": "desk",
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


VlmGroundingFn = Callable[[SegmentedObject3D, Sequence[np.ndarray]], GroundedSemantics | str]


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


def parse_vlm_grounding_json(raw_text: str, candidate: SegmentedObject3D) -> GroundedSemantics:
    """Parse and deterministically normalize VLM JSON output against ASA taxonomy and 3D metric geometry."""
    if candidate.reaches_ceiling:
        return GroundedSemantics(
            is_discrete_object=False,
            label="structural_column",
            desc="Load-bearing floor-to-ceiling architectural column.",
            asa_kind="structure",
        )

    payload = json.loads(_strip_json_fence(raw_text))
    if not isinstance(payload, dict):
        raise ValueError("VLM response must be a JSON object")

    is_obj = bool(payload.get("is_discrete_object", False))
    label = sanitize_slug(str(payload.get("label", candidate.label)), fallback="fixture")
    desc = str(payload.get("desc", f"Segmented 3D {label.replace('_', ' ')}.")).strip() or f"Segmented 3D {label}."

    kind_raw = str(payload.get("asa_kind", "box")).strip().lower().removeprefix("kind::")
    asa_kind = kind_raw if kind_raw in VALID_ASA_KINDS else "box"

    # Metric 3D geometry sanity reconciliation: elongated low horizontal fixtures (>= 1.25 m x <= 0.68 m) are benches, not plants
    span_xy = max(candidate.width, candidate.depth)
    if asa_kind == "plant" and span_xy >= 1.25 and candidate.height <= 0.68:
        asa_kind = "bench"
        if "plant" in label:
            label = "bench"

    mount_raw = str(payload.get("asa_mount", "floor")).strip().lower().removeprefix("mount::")
    asa_mount = mount_raw if mount_raw in VALID_ASA_MOUNTS else "floor"
    if candidate.z_min_rel >= 0.45 and asa_mount == "floor":
        asa_mount = "wall"

    asa_hoi = _filter_allowed(payload.get("asa_hoi"), VALID_ASA_HOI, default=(), limit=2)
    if asa_kind in ("bench", "chair", "sofa", "stool") and "sit" not in asa_hoi:
        asa_hoi = ("sit", *asa_hoi)[:2]
    elif asa_kind in ("dispenser", "counter") and "touch" not in asa_hoi:
        asa_hoi = ("touch", *asa_hoi)[:2]
    elif asa_kind == "sign" and "see" not in asa_hoi:
        asa_hoi = ("see", *asa_hoi)[:2]

    asa_domain = _filter_allowed(payload.get("asa_domain"), VALID_ASA_DOMAINS, default=("common",), limit=2)
    asa_color = _filter_allowed(payload.get("asa_color"), VALID_ASA_COLORS, default=("gray",), limit=2)
    asa_material = _filter_allowed(payload.get("asa_material"), VALID_ASA_MATERIALS, default=("metal",), limit=2)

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
    """Assemble canonical ASA tags in `facet::value` order."""
    tags = [*(f"domain::{d}" for d in semantics.asa_domain), f"kind::{semantics.asa_kind}", f"mount::{semantics.asa_mount}"]
    tags.extend(f"hoi::{h}" for h in semantics.asa_hoi)
    tags.extend(f"color::{c}" for c in semantics.asa_color)
    tags.extend(f"material::{m}" for m in semantics.asa_material)
    return tags


def world_to_bundle_transform(cx: float, cy: float, z_floor: float, yaw: float) -> np.ndarray:
    """Rigid 4x4 `to_target` transform mapping world-frame Gaussians into object-centered bundle frame (`z=0` at floor)."""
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
    floor_margin_m: float = 0.02,
    max_scale: float = 0.35,
    min_opacity: float = 0.05,
) -> CarvedBundleResult:
    """Carve a discrete 3DGS object bundle via `frame_splat`, bake a watertight collider, and verify 0 ASA lint findings."""
    slug = sanitize_slug(semantics.label)
    model_name = f"{slug}_{index:03d}"
    bundle_dir = assets_object_root / model_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    bundle_T_world = world_to_bundle_transform(candidate.cx, candidate.cy, candidate.z_floor, candidate.yaw)
    to_target = bundle_T_world @ np.asarray(world_T_source, dtype=np.float64) if world_T_source is not None else bundle_T_world
    crop = ObjectCrop(
        width=max(0.16, candidate.width),
        depth=max(0.16, candidate.depth),
        height=max(0.16, candidate.height),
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
    )
