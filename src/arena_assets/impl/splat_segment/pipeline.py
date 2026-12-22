"""End-to-end scan-agnostic 3DGS world segmentation, Face.POS_Y orientation, background subtraction, and wall flattening."""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from arena_assets.impl import ANNOTATION_NAME
from arena_assets.impl.collider_gen.gaussians import GaussianSet
from arena_assets.impl.splat_segment.background import (
    BackgroundSubtractReport,
    CarvedBox3D,
    break_bundle_hardlinks,
    subtract_carved_obbs_from_background_bundle,
)
from arena_assets.impl.splat_segment.grounding import (
    CarvedBundleResult,
    FloorFreeFn,
    VlmGroundingFn,
    carve_and_annotate_splat_object,
    choose_free_floor_face_quadrant,
    parse_vlm_grounding_json,
    rotate_carved_bundle_quadrant,
)
from arena_assets.impl.splat_segment.lifting import (
    ClusterConfig,
    MaskObservation2D,
    SegmentedObject3D,
    fuse_multiview_clusters,
)
from arena_assets.impl.splat_segment.tactile import (
    TactileConfig,
    extract_tactile_polylines,
)
from arena_assets.impl.splat_segment.walls import (
    CarvedFootprint2D,
    WallChain2D,
    flatten_carved_wall_protrusions,
    point_in_obb,
    rasterize_wall_strokes_mask,
)


@dataclass(frozen=True)
class SplatSegmentConfig:
    """Configuration for end-to-end 3DGS world segmentation and post-carve geometric hygiene."""

    scan_object_name: str = "link_scan"
    skip_object_names: tuple[str, ...] = ("link_scan", "link_ceiling")
    xy_margin_m: float = 0.06
    floor_keep_m: float = 0.04
    top_margin_m: float = 0.08
    wall_margin_m: float = 0.14
    orient_faces: bool = True
    subtract_background: bool = True
    flatten_walls: bool = True
    dry_run: bool = False


@dataclass(frozen=True)
class SplatSegmentSummary:
    """Summary of operations performed by ``run_splat_world_pipeline``."""

    world_dir: Path
    carved_objects_found: int
    rotated_face_objects: tuple[str, ...]
    unlinked_files: int
    gaussians_before: int
    gaussians_kept: int
    gaussians_dropped: int
    triangles_before: int
    triangles_kept: int
    triangles_dropped: int
    walls_before: int
    walls_after: int
    flattened_bulges: int
    dropped_wall_loops: int
    tactile_polylines: int
    dry_run: bool


def _parse_pose_dict_or_seq(pose_obj: object) -> tuple[float, float, float, float]:
    if isinstance(pose_obj, dict):
        x = float(pose_obj.get("x", 0.0))
        y = float(pose_obj.get("y", 0.0))
        z = float(pose_obj.get("z", 0.0))
        yaw = float(pose_obj.get("yaw", 0.0))
        return (x, y, z, yaw)
    if isinstance(pose_obj, list | tuple) and len(pose_obj) >= 2:
        x = float(pose_obj[0])
        y = float(pose_obj[1])
        if len(pose_obj) == 3:
            return (x, y, 0.0, float(pose_obj[2]))
        if len(pose_obj) >= 6:
            return (x, y, float(pose_obj[2]), float(pose_obj[5]))
        if len(pose_obj) >= 4:
            return (x, y, float(pose_obj[2]), float(pose_obj[3]))
        return (x, y, 0.0, 0.0)
    return (0.0, 0.0, 0.0, 0.0)


def _pose_to_matrix4(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    c_val = math.cos(yaw)
    s_val = math.sin(yaw)
    return np.array(
        [
            [c_val, -s_val, 0.0, x],
            [s_val, c_val, 0.0, y],
            [0.0, 0.0, 1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _build_map_free_probe(world_dir: Path) -> FloorFreeFn | None:
    map_yaml = world_dir / "map" / "0.yaml"
    if not map_yaml.is_file():
        return None
    meta = yaml.safe_load(map_yaml.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        return None
    img_path = world_dir / "map" / str(meta.get("image", "0.png"))
    if not img_path.is_file():
        return None
    Image.MAX_IMAGE_PIXELS = None
    arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
    res = float(meta.get("resolution", 0.05))
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    ox = float(origin[0])
    oy = float(origin[1])
    h_px, w_px = arr.shape

    def _is_free(wx: float, wy: float) -> bool:
        col = int((wx - ox) / res)
        row = h_px - 1 - int((wy - oy) / res)
        if 0 <= row < h_px and 0 <= col < w_px:
            return int(arr[row, col]) >= 200
        return False

    return _is_free


def ground_and_carve_candidates(
    candidates: Sequence[SegmentedObject3D],
    source_usd: Path,
    assets_object_root: Path,
    ground_fn: VlmGroundingFn,
    *,
    walls: Sequence[WallChain2D] = (),
    is_free_fn: FloorFreeFn | None = None,
    source_collider_mesh: Path | None = None,
    world_T_source: np.ndarray | None = None,
    crops_fn: Callable[[SegmentedObject3D], Sequence[np.ndarray]] | None = None,
    first_index: int = 1,
) -> list[CarvedBundleResult]:
    """Ground each 3D candidate's ASA semantics and carve the discrete objects into bundles, numbered from ``first_index``.

    ``ground_fn`` gets the candidate and the views ``crops_fn`` picks for it (none without ``crops_fn``).
    """
    carved: list[CarvedBundleResult] = []
    idx = first_index
    for cand in candidates:
        resp = ground_fn(cand, crops_fn(cand) if crops_fn is not None else ())
        sem = parse_vlm_grounding_json(resp, cand) if isinstance(resp, str) else resp
        if not sem.is_discrete_object:
            continue
        bundle = carve_and_annotate_splat_object(
            source_usd=source_usd,
            assets_object_root=assets_object_root,
            candidate=cand,
            semantics=sem,
            index=idx,
            source_collider_mesh=source_collider_mesh,
            world_T_source=world_T_source,
            walls=walls,
            is_free_fn=is_free_fn,
        )
        carved.append(bundle)
        idx += 1
    return carved


def segment_multiview_and_carve(
    source_usd: Path,
    assets_object_root: Path,
    gaussians: GaussianSet,
    total_visibility: np.ndarray,
    observations: Sequence[MaskObservation2D],
    ground_fn: VlmGroundingFn,
    *,
    floor_z_per_gaussian: np.ndarray | None = None,
    walls: Sequence[WallChain2D] = (),
    is_free_fn: FloorFreeFn | None = None,
    cluster_cfg: ClusterConfig | None = None,
    source_collider_mesh: Path | None = None,
    world_T_source: np.ndarray | None = None,
) -> list[CarvedBundleResult]:
    """Fuse 2D multi-view masks into 3D clusters, ground ASA semantics dynamically, orient ``Face.POS_Y``, and carve bundles."""
    clusters = fuse_multiview_clusters(
        gaussians,
        total_visibility,
        observations,
        floor_z_per_gaussian=floor_z_per_gaussian,
        config=cluster_cfg,
    )
    return ground_and_carve_candidates(
        clusters,
        source_usd,
        assets_object_root,
        ground_fn,
        walls=walls,
        is_free_fn=is_free_fn,
        source_collider_mesh=source_collider_mesh,
        world_T_source=world_T_source,
    )


def run_splat_world_pipeline(
    world_dir: Path,
    *,
    out_world: Path | None = None,
    config: SplatSegmentConfig | None = None,
    tactile_ortho_png: Path | None = None,
    tactile_origin_xy: tuple[float, float] = (0.0, 0.0),
    tactile_res_m: float = 0.02,
) -> SplatSegmentSummary:
    """Run scan-agnostic Face.POS_Y orientation, background splat/collider subtraction, and watertight wall flattening."""
    cfg = config or SplatSegmentConfig()
    src_dir = world_dir.resolve()
    target_dir = out_world.resolve() if out_world is not None else src_dir

    if not (src_dir / "world.yaml").is_file():
        raise FileNotFoundError(f"world.yaml not found in {src_dir}")

    if target_dir != src_dir and not cfg.dry_run:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(src_dir, target_dir)

    active_dir = src_dir if cfg.dry_run else target_dir
    world_yaml_path = active_dir / "world.yaml"
    world_doc = yaml.safe_load(world_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(world_doc, dict) or not isinstance(world_doc.get("levels"), list) or not world_doc["levels"]:
        raise ValueError(f"{world_yaml_path} has no valid levels list")

    level0: dict[str, object] = world_doc["levels"][0]
    raw_walls = level0.get("walls")
    wall_dicts: list[dict[str, object]] = list(raw_walls) if isinstance(raw_walls, list) else []
    wall_chains: list[WallChain2D] = []
    for w in wall_dicts:
        raw_path = w.get("path")
        pts_list = raw_path if isinstance(raw_path, list) else []
        wall_chains.append(
            WallChain2D(
                path=tuple((float(pt[0]), float(pt[1])) for pt in pts_list if isinstance(pt, list | tuple) and len(pt) >= 2),
                closed=bool(w.get("closed", False)),
                kind=str(w.get("kind", "scan_boundary")),
            )
        )

    raw_objects = level0.get("objects")
    obj_dicts: list[dict[str, object]] = list(raw_objects) if isinstance(raw_objects, list) else []
    assets_obj_root = active_dir / "assets" / "Common" / "Object"

    scan_entry = next((o for o in obj_dicts if str(o.get("name", "")) == cfg.scan_object_name), None)
    skip_set = set(cfg.skip_object_names)
    carved_entries = [o for o in obj_dicts if str(o.get("name", "")) not in skip_set]

    is_free_fn = _build_map_free_probe(active_dir)
    rotated_names: list[str] = []
    boxes_3d: list[CarvedBox3D] = []
    floor_footprints: list[CarvedFootprint2D] = []

    for obs in carved_entries:
        oname = str(obs.get("name", ""))
        mname = str(obs.get("model", "")).split("/")[-1]
        bdir = assets_obj_root / mname
        ann_file = bdir / ANNOTATION_NAME
        if not ann_file.is_file():
            continue
        ann_data = yaml.safe_load(ann_file.read_text(encoding="utf-8"))
        if not isinstance(ann_data, dict) or not isinstance(ann_data.get("bounding_box"), list):
            continue
        bb = ann_data["bounding_box"]
        xmin, xmax = float(bb[0][0]), float(bb[0][1])
        ymin, ymax = float(bb[1][0]), float(bb[1][1])
        zmin, zmax = (float(bb[2][0]), float(bb[2][1])) if len(bb) >= 3 else (0.0, 1.5)
        width = xmax - xmin
        depth = ymax - ymin
        height = max(0.10, zmax)
        ox, oy, oz, oyaw = _parse_pose_dict_or_seq(obs.get("pose"))
        tags_raw = ann_data.get("tags")
        tags = [str(t) for t in tags_raw] if isinstance(tags_raw, list) else []
        is_wall_mounted = "mount::wall" in tags

        if cfg.orient_faces and not is_wall_mounted and wall_chains:
            k = choose_free_floor_face_quadrant(
                ox,
                oy,
                width,
                depth,
                oyaw,
                wall_chains,
                is_free_fn=is_free_fn,
            )
            if k != 0:
                rotated_names.append(oname)
                if not cfg.dry_run:
                    dyaw = rotate_carved_bundle_quadrant(bdir, mname, k)
                    oyaw = round(math.atan2(math.sin(oyaw + dyaw), math.cos(oyaw + dyaw)), 4)
                    pose_field = obs.get("pose")
                    if isinstance(pose_field, dict):
                        pose_field["yaw"] = oyaw
                    else:
                        obs["pose"] = {"x": ox, "y": oy, "z": oz, "yaw": oyaw}
                    ann_reloaded = yaml.safe_load(ann_file.read_text(encoding="utf-8"))
                    bb = ann_reloaded["bounding_box"]
                    xmin, xmax = float(bb[0][0]), float(bb[0][1])
                    ymin, ymax = float(bb[1][0]), float(bb[1][1])
                    width = xmax - xmin
                    depth = ymax - ymin
                else:
                    theta = oyaw + 0.5 * math.pi * k
                    oyaw = math.atan2(math.sin(theta), math.cos(theta))
                    if k % 2 == 1:
                        width, depth = depth, width

        loc_ox = 0.5 * (xmin + xmax)
        loc_oy = 0.5 * (ymin + ymax)
        boxes_3d.append(
            CarvedBox3D(
                name=oname,
                cx=ox,
                cy=oy,
                z_floor=oz if not is_wall_mounted else oz - max(0.5, zmin),
                width=width,
                depth=depth,
                height=height if not is_wall_mounted else height + max(0.5, zmin),
                yaw=oyaw,
                local_offset_x=loc_ox,
                local_offset_y=loc_oy,
                xy_margin=cfg.xy_margin_m,
                floor_keep_m=cfg.floor_keep_m,
                top_margin=cfg.top_margin_m,
            )
        )
        if not is_wall_mounted:
            floor_footprints.append(
                CarvedFootprint2D(
                    name=oname,
                    cx=ox,
                    cy=oy,
                    width=width,
                    depth=depth,
                    yaw=oyaw,
                    local_offset_x=loc_ox,
                    local_offset_y=loc_oy,
                )
            )

    sub_report = BackgroundSubtractReport(0, 0, 0, 0, 0, 0, 0)
    if cfg.subtract_background and scan_entry is not None and boxes_3d:
        scan_model = str(scan_entry.get("model", "")).split("/")[-1]
        scan_bdir = assets_obj_root / scan_model
        sx, sy, sz, syaw = _parse_pose_dict_or_seq(scan_entry.get("pose"))
        w_T_scan = _pose_to_matrix4(sx, sy, sz, syaw)
        if not cfg.dry_run and scan_bdir.is_dir():
            for extra_skip in cfg.skip_object_names:
                extra_entry = next((o for o in obj_dicts if str(o.get("name", "")) == extra_skip), None)
                if extra_entry is not None:
                    em = str(extra_entry.get("model", "")).split("/")[-1]
                    if (assets_obj_root / em).is_dir():
                        _ = break_bundle_hardlinks(assets_obj_root / em)
            sub_report = subtract_carved_obbs_from_background_bundle(
                scan_bdir,
                scan_model,
                boxes_3d,
                world_T_bundle=w_T_scan,
            )

    walls_before = len(wall_chains)
    walls_after = walls_before
    flattened_bulges = 0
    dropped_loops = 0
    if cfg.flatten_walls and wall_chains and floor_footprints:
        w_rep = flatten_carved_wall_protrusions(wall_chains, floor_footprints, margin=cfg.wall_margin_m)
        walls_after = len(w_rep.walls)
        flattened_bulges = w_rep.flattened_bulges
        dropped_loops = w_rep.dropped_loops
        if not cfg.dry_run:
            level0["walls"] = [{"path": [[round(float(x), 4), round(float(y), 4)] for x, y in wc.path], "closed": wc.closed, "kind": wc.kind} for wc in w_rep.walls]
            map_yaml = active_dir / "map" / "0.yaml"
            if map_yaml.is_file():
                meta = yaml.safe_load(map_yaml.read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    map_png = active_dir / "map" / str(meta.get("image", "0.png"))
                    if map_png.is_file():
                        Image.MAX_IMAGE_PIXELS = None
                        img_arr = np.asarray(Image.open(map_png))
                        gray = img_arr[:, :, 0].copy() if img_arr.ndim == 3 else img_arr.copy()
                        h_px, w_px = gray.shape
                        res = float(meta.get("resolution", 0.05))
                        origin = meta.get("origin", [0.0, 0.0, 0.0])
                        ox0, oy0 = float(origin[0]), float(origin[1])
                        for fp in floor_footprints:
                            hx, hy = fp.half_extents(cfg.wall_margin_m + 0.02)
                            rad = math.hypot(hx, hy) + 0.10
                            c0 = max(0, int((fp.cx - rad - ox0) / res))
                            c1 = min(w_px - 1, int((fp.cx + rad - ox0) / res) + 1)
                            r0 = max(0, h_px - 1 - int((fp.cy + rad - oy0) / res) - 1)
                            r1 = min(h_px - 1, h_px - 1 - int((fp.cy - rad - oy0) / res) + 1)
                            for r_i in range(r0, r1 + 1):
                                wy = oy0 + (h_px - 1 - r_i + 0.5) * res
                                for c_i in range(c0, c1 + 1):
                                    wx = ox0 + (c_i + 0.5) * res
                                    if point_in_obb((wx, wy), fp, margin=cfg.wall_margin_m + 0.02):
                                        gray[r_i, c_i] = 255
                        strokes = rasterize_wall_strokes_mask(
                            w_rep.walls,
                            origin_xy=(ox0, oy0),
                            resolution=res,
                            width_px=w_px,
                            height_px=h_px,
                        )
                        gray[strokes] = 0
                        out_img = np.stack([gray, gray, gray], axis=-1) if img_arr.ndim == 3 else gray
                        Image.fromarray(out_img).save(map_png)

    tactile_count = 0
    if tactile_ortho_png is not None and tactile_ortho_png.is_file():
        Image.MAX_IMAGE_PIXELS = None
        ortho = np.asarray(Image.open(tactile_ortho_png).convert("RGB"), dtype=np.uint8)
        valid_floor = np.any(ortho > 4, axis=2)
        polylines = extract_tactile_polylines(
            ortho,
            valid_floor,
            x_min=tactile_origin_xy[0],
            y_max=tactile_origin_xy[1],
            config=TactileConfig(pixel_m=tactile_res_m),
        )
        tactile_count = len(polylines)
        if not cfg.dry_run:
            level0["tactile_paths"] = [
                {
                    "name": pl.name,
                    "width": pl.width,
                    "path": [[round(float(px), 3), round(float(py), 3)] for px, py in pl.path],
                }
                for pl in polylines
            ]

    if not cfg.dry_run:
        world_yaml_path.write_text(yaml.safe_dump(world_doc, sort_keys=False), encoding="utf-8")

    return SplatSegmentSummary(
        world_dir=active_dir,
        carved_objects_found=len(boxes_3d),
        rotated_face_objects=tuple(rotated_names),
        unlinked_files=sub_report.unlinked_files,
        gaussians_before=sub_report.gaussians_before,
        gaussians_kept=sub_report.gaussians_kept,
        gaussians_dropped=sub_report.gaussians_dropped,
        triangles_before=sub_report.triangles_before,
        triangles_kept=sub_report.triangles_kept,
        triangles_dropped=sub_report.triangles_dropped,
        walls_before=walls_before,
        walls_after=walls_after,
        flattened_bulges=flattened_bulges,
        dropped_wall_loops=dropped_loops,
        tactile_polylines=tactile_count,
        dry_run=cfg.dry_run,
    )
