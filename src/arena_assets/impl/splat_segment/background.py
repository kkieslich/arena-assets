"""Subtract carved 3DGS object OBBs from a background scene splat and collider with hardlink-breaking safety."""

from __future__ import annotations

import math
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pxr import Gf, Usd, UsdGeom, UsdVol, Vt

from arena_assets.impl import collider
from arena_assets.impl.splat import EXTENT_PAD_SCALES, particle_fields
from arena_assets.utils.mesh_io import read_mesh


@dataclass(frozen=True)
class CarvedBox3D:
    """World-frame oriented 3D bounding box of an object carved out of a background scan."""

    name: str
    cx: float
    cy: float
    z_floor: float
    width: float
    depth: float
    height: float
    yaw: float = 0.0
    local_offset_x: float = 0.0
    local_offset_y: float = 0.0
    xy_margin: float = 0.06
    floor_keep_m: float = 0.04
    top_margin: float = 0.08


@dataclass(frozen=True)
class BackgroundSubtractReport:
    """Summary counts from subtracting carved 3DGS object boxes from a background scan bundle."""

    unlinked_files: int
    gaussians_before: int
    gaussians_kept: int
    gaussians_dropped: int
    triangles_before: int
    triangles_kept: int
    triangles_dropped: int


def break_bundle_hardlinks(bundle_dir: Path) -> int:
    """Ensure every regular file under ``bundle_dir`` has ``st_nlink == 1`` before mutation."""
    broken = 0
    if not bundle_dir.is_dir():
        return 0
    for item in sorted(bundle_dir.rglob("*")):
        if item.is_file() and not item.is_symlink() and os.stat(item).st_nlink > 1:
            tmp = item.with_name(f".{item.name}.unlink_tmp")
            shutil.copy2(item, tmp)
            os.replace(tmp, item)
            broken += 1
    return broken


def subtract_carved_boxes_from_points(
    world_xyz: NDArray[np.floating],
    boxes: Sequence[CarvedBox3D],
) -> NDArray[np.bool_]:
    """Return boolean ``keep`` mask preserving floor points ``z <= z_floor + floor_keep_m`` and points outside all boxes."""
    pts = np.asarray(world_xyz, dtype=np.float64)
    keep = np.ones(len(pts), dtype=np.bool_)
    if len(pts) == 0 or not boxes:
        return keep

    wx = pts[:, 0]
    wy = pts[:, 1]
    wz = pts[:, 2]

    for box in boxes:
        hx = 0.5 * max(0.0, box.width) + box.xy_margin
        hy = 0.5 * max(0.0, box.depth) + box.xy_margin
        reach = math.hypot(hx + abs(box.local_offset_x), hy + abs(box.local_offset_y)) + 0.02
        z_lo = box.z_floor + box.floor_keep_m
        z_hi = box.z_floor + max(box.floor_keep_m + 0.05, box.height) + box.top_margin

        coarse = keep & (wz > z_lo) & (wz <= z_hi) & (wx >= box.cx - reach) & (wx <= box.cx + reach) & (wy >= box.cy - reach) & (wy <= box.cy + reach)
        idxs = np.nonzero(coarse)[0]
        if len(idxs) == 0:
            continue

        dx = wx[idxs] - box.cx
        dy = wy[idxs] - box.cy
        c_val = math.cos(-box.yaw)
        s_val = math.sin(-box.yaw)
        lx = c_val * dx - s_val * dy - box.local_offset_x
        ly = s_val * dx + c_val * dy - box.local_offset_y
        inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
        keep[idxs[inside]] = False

    return keep


def _per_particle_f64(prim: Usd.Prim, attr_base: str) -> NDArray[np.float64] | None:
    for candidate in (attr_base, f"{attr_base}h"):
        attr = prim.GetAttribute(candidate)
        val = attr.Get() if attr.IsValid() else None
        if val is not None and len(val) > 0:
            return np.asarray(val, dtype=np.float64)
    return None


def _copy_filtered_particle_field(src_prim: Usd.Prim, dst_prim: Usd.Prim, keep: NDArray[np.bool_]) -> None:
    kept = np.nonzero(keep)[0]
    count = len(keep)
    local_xf = np.asarray(UsdGeom.Xformable(src_prim).GetLocalTransformation(Usd.TimeCode.Default()), dtype=np.float64)
    if not np.allclose(local_xf, np.eye(4)):
        _ = UsdGeom.Xformable(dst_prim).AddTransformOp().Set(Gf.Matrix4d(local_xf.tolist()))
    for schema in src_prim.GetPrimTypeInfo().GetAppliedAPISchemas():
        _ = dst_prim.AddAppliedSchema(schema)

    for attr in src_prim.GetAuthoredAttributes():
        aname = attr.GetName()
        if aname.startswith("xformOp") or aname == "extent":
            continue
        val = attr.Get()
        dst_attr = dst_prim.CreateAttribute(aname, attr.GetTypeName(), custom=attr.IsCustom())
        if val is None:
            continue
        if attr.GetTypeName().isArray and len(val) > 0 and len(val) % count == 0:
            arr = np.asarray(val)
            stride = len(arr) // count
            pick = (kept[:, None] * stride + np.arange(stride)).ravel()
            if arr.dtype.kind in "fiub":
                val = type(val).FromNumpy(arr[pick])
            else:
                val = type(val)([val[int(i)] for i in pick])
        _ = dst_attr.Set(val)

    pos = _per_particle_f64(src_prim, "positions")
    scales = _per_particle_f64(src_prim, "scales")
    if pos is not None and len(kept) > 0:
        kept_pos = pos[kept]
        pad = EXTENT_PAD_SCALES * float(scales[kept].max()) if (scales is not None and len(kept) > 0) else 0.0
        ext = np.array([kept_pos.min(0) - pad, kept_pos.max(0) + pad], dtype=np.float32)
        _ = UsdGeom.Boundable(dst_prim).CreateExtentAttr(Vt.Vec3fArray.FromNumpy(ext))


def subtract_carved_obbs_from_background_bundle(
    bundle_dir: Path,
    name: str,
    boxes: Sequence[CarvedBox3D],
    *,
    world_T_bundle: NDArray[np.floating] | None = None,
) -> BackgroundSubtractReport:
    """Unlink any shared hardlinks in ``bundle_dir`` and subtract ``boxes`` from ``<name>.gaussians.usdc`` and colliders."""
    unlinked = break_bundle_hardlinks(bundle_dir)
    w_T_b = np.asarray(world_T_bundle, dtype=np.float64) if world_T_bundle is not None else np.eye(4, dtype=np.float64)

    usda_path = bundle_dir / f"{name}.usda"
    usdc_path = bundle_dir / f"{name}.gaussians.usdc"
    g_before = 0
    g_kept = 0

    splat_file = usdc_path if usdc_path.is_file() else (usda_path if usda_path.is_file() else None)
    if splat_file is not None:
        wrapper_stage = Usd.Stage.Open(str(usda_path)) if usda_path.is_file() else None
        wrapper_fields = particle_fields(wrapper_stage) if wrapper_stage is not None else []
        raw_stage = Usd.Stage.Open(str(splat_file))
        raw_fields = [p for p in raw_stage.Traverse() if p.IsA(UsdVol.ParticleField)]

        field_keeps: list[tuple[Usd.Prim, NDArray[np.bool_]]] = []
        for idx, r_prim in enumerate(raw_fields):
            pos = _per_particle_f64(r_prim, "positions")
            if pos is None:
                continue
            if idx < len(wrapper_fields):
                b_T_f = np.asarray(
                    UsdGeom.Xformable(wrapper_fields[idx]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                    dtype=np.float64,
                ).T
            else:
                b_T_f = np.asarray(
                    UsdGeom.Xformable(r_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                    dtype=np.float64,
                ).T
            w_T_f = w_T_b @ b_T_f
            world_pts = pos @ w_T_f[:3, :3].T + w_T_f[:3, 3]
            keep = subtract_carved_boxes_from_points(world_pts, boxes)
            g_before += len(keep)
            g_kept += int(keep.sum())
            field_keeps.append((r_prim, keep))

        if field_keeps and g_kept < g_before:
            tmp_splat = bundle_dir / f".{name}.sub_tmp{splat_file.suffix}"
            if tmp_splat.exists():
                tmp_splat.unlink()
            out_stage = Usd.Stage.CreateNew(str(tmp_splat))
            _ = UsdGeom.SetStageUpAxis(out_stage, UsdGeom.GetStageUpAxis(raw_stage))
            _ = UsdGeom.SetStageMetersPerUnit(out_stage, UsdGeom.GetStageMetersPerUnit(raw_stage))
            default_prim = raw_stage.GetDefaultPrim()
            root_path = str(default_prim.GetPath()) if default_prim.IsValid() else "/Gaussians"
            out_stage.SetDefaultPrim(UsdGeom.Xform.Define(out_stage, root_path).GetPrim())
            for r_prim, keep in field_keeps:
                if keep.any():
                    dst_prim = out_stage.DefinePrim(str(r_prim.GetPath()), r_prim.GetTypeName())
                    _copy_filtered_particle_field(r_prim, dst_prim, keep)
            out_stage.GetRootLayer().Save()
            if splat_file.exists():
                splat_file.unlink()
            os.replace(tmp_splat, splat_file)

    col_path = bundle_dir / f"{name}{collider.SUFFIX}"
    t_before = 0
    t_kept = 0
    if col_path.is_file():
        pts, tris = read_mesh(col_path)
        t_before = int(len(tris))
        if t_before > 0 and boxes:
            world_verts = pts @ w_T_b[:3, :3].T + w_T_b[:3, 3]
            vert_keep = subtract_carved_boxes_from_points(world_verts, boxes)
            centroids = world_verts[tris].mean(axis=1)
            cent_keep = subtract_carved_boxes_from_points(centroids, boxes)
            tri_keep = vert_keep[tris].all(axis=1) & cent_keep
            t_kept = int(tri_keep.sum())
            if 0 < t_kept < t_before:
                used_v, remapped = np.unique(tris[tri_keep], return_inverse=True)
                kept_pts = pts[used_v]
                kept_tris = remapped.reshape(-1, 3)
                if col_path.exists():
                    col_path.unlink()
                if (bundle_dir / f"{name}.sdf").exists():
                    collider.collision_only_sdf(bundle_dir, name)
                collider.bake(bundle_dir, name, kept_pts, kept_tris)
            else:
                t_kept = t_before
        else:
            t_kept = t_before

    return BackgroundSubtractReport(
        unlinked_files=unlinked,
        gaussians_before=g_before,
        gaussians_kept=g_kept,
        gaussians_dropped=g_before - g_kept,
        triangles_before=t_before,
        triangles_kept=t_kept,
        triangles_dropped=t_before - t_kept,
    )
