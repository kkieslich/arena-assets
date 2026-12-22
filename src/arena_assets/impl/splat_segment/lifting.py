"""Scan-agnostic 2D->3D Gaussian mask transmittance lifting and multi-view 3D instance consensus clustering."""

from __future__ import annotations

import collections
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import attrs
import numpy as np

from arena_assets.impl.collider_gen.cameras import Camera
from arena_assets.impl.collider_gen.gaussians import GaussianSet
from arena_assets.impl.collider_gen.render import GpuGaussianScene

if TYPE_CHECKING:
    import shapely


@attrs.frozen
class MaskObservation2D:
    """One 2D open-vocabulary instance mask lifted onto 3D Gaussians from a single virtual view."""

    view_id: str
    spot_idx: int
    label: str
    score: float
    embedding: np.ndarray
    gaussian_ids: np.ndarray
    gaussian_weights: np.ndarray
    mask_index: int = -1
    """Index of the mask in the view's ``masks_2d`` this observation was lifted from."""


@attrs.frozen
class ClusterConfig:
    """Hyperparameters for scan-agnostic multi-view 3D Gaussian instance consensus clustering."""

    voxel_size_m: float = 0.08
    core_voxel_size_m: float = 0.12
    min_views: int = 2
    min_iou_3d: float = 0.14
    min_overlap_coef: float = 0.34
    min_cosine_sim: float = 0.60
    max_centroid_dist_m: float = 1.85
    min_gaussians: int = 30
    min_core_gaussians: int | None = None
    """Gaussians a candidate keeps after floater pruning (``None``: ``min_gaussians``)."""
    min_vis_ratio: float = 0.18
    min_accum_weight: float = 0.15
    max_object_span_m: float = 5.2
    wall_slice_m: tuple[float, float, float] = (3.2, 0.14, 2.15)
    """A candidate longer than the first, thinner than the second, and taller than the third is a slice of wall paint."""
    min_box_m: float = 0.12
    min_height_m: float = 0.15
    ceiling_band_m: tuple[float, float] = (2.25, 2.95)
    min_ceiling_column_gaussians: int = 100
    min_ceiling_mid_gaussians: int | None = None
    """Gaussians between 1.2 m and the ceiling band a ceiling-reaching footprint needs (``None``: ``min_ceiling_column_gaussians``)."""


@attrs.frozen
class SegmentedObject3D:
    """One discrete 3D Gaussian cluster fused across multiple virtual viewpoints."""

    cand_id: str
    num_views: int
    num_masks: int
    gaussian_ids: np.ndarray
    label: str
    label_votes: dict[str, float]
    cx: float
    cy: float
    z_floor: float
    z_min_rel: float
    z_max_rel: float
    width: float
    depth: float
    height: float
    yaw: float
    reaches_ceiling: bool
    upper_column_gaussians: int
    member_ids: tuple[int, ...] = ()
    """Indices of the fused ``MaskObservation2D`` observations, for fetching the views that saw the object."""


def min_area_rect(pts_xy: np.ndarray) -> tuple[float, float, float, float, float]:
    """Minimum-area rectangle around all points ``(cx, cy, width, depth, yaw_rad)``, sides at least 0.08 m."""
    import cv2

    (cx, cy), (rw, rh), angle_deg = cv2.minAreaRect(np.ascontiguousarray(np.asarray(pts_xy).reshape(-1, 2), dtype=np.float32))
    yaw = math.radians(float(angle_deg))
    return float(cx), float(cy), max(0.08, float(rw)), max(0.08, float(rh)), math.atan2(math.sin(yaw), math.cos(yaw))


def percentile_box(pts_xy: np.ndarray, cx: float, cy: float, yaw: float, min_side_m: float = 0.12) -> tuple[float, float, float, float]:
    """The 2nd-98th percentile extents of the points along ``yaw`` around ``(cx, cy)``: ``(cx, cy, width, depth)`` of the recentred box."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    ca, sa = math.cos(yaw), math.sin(yaw)
    lx = (pts[:, 0] - cx) * ca + (pts[:, 1] - cy) * sa
    ly = -(pts[:, 0] - cx) * sa + (pts[:, 1] - cy) * ca
    x_lo, x_hi = float(np.percentile(lx, 2)), float(np.percentile(lx, 98))
    y_lo, y_hi = float(np.percentile(ly, 2)), float(np.percentile(ly, 98))
    mid_lx, mid_ly = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
    return cx + mid_lx * ca - mid_ly * sa, cy + mid_lx * sa + mid_ly * ca, max(min_side_m, x_hi - x_lo), max(min_side_m, y_hi - y_lo)


def oriented_bbox_2d(pts_xy: np.ndarray, min_side_m: float = 0.12) -> tuple[float, float, float, float, float]:
    """Oriented 2D box ``(cx, cy, width, depth, yaw_rad)``: the minimum-area rectangle's direction, the points' 2nd-98th percentile extents."""
    cx, cy, _, _, yaw = min_area_rect(pts_xy)
    bx, by, w, d = percentile_box(pts_xy, cx, cy, yaw, min_side_m)
    return bx, by, w, d, yaw


def _voxel_hash(means: np.ndarray, voxel_m: float) -> np.ndarray:
    v = np.floor(np.asarray(means) / voxel_m).astype(np.int64)
    return (v[:, 0] * 73856093) ^ (v[:, 1] * 19349663) ^ (v[:, 2] * 83492791)


def lift_view_masks(
    scene: GpuGaussianScene,
    gaussians: GaussianSet,
    camera: Camera,
    masks_2d: np.ndarray,
    labels: Sequence[str],
    scores: Sequence[float],
    embeddings: np.ndarray,
    *,
    view_id: str,
    spot_idx: int = 0,
    floor_z_per_gaussian: np.ndarray | None = None,
    height_band_m: tuple[float, float] = (0.06, 2.50),
    max_depth: float = 18.0,
    min_weight: float = 0.05,
    min_visibility_share: float = 0.28,
    min_gaussians: int = 8,
    core_radius_m: float = 2.2,
    min_core_gaussians: int = 6,
    voxel_m: float = 0.08,
    min_voxels: int = 4,
) -> tuple[list[MaskObservation2D], np.ndarray]:
    """Lift M 2D masks from `camera` onto 3D Gaussians via exact transmittance weights.

    A Gaussian joins a mask when the mask holds at least ``min_weight`` of its transmittance weight in this view and at
    least ``min_visibility_share`` of all its weight in this view; a mask keeps the Gaussians within ``core_radius_m`` of
    their median, and is dropped below ``min_gaussians`` hits, ``min_core_gaussians`` kept, or ``min_voxels`` distinct
    ``voxel_m`` voxels.
    """
    m_arr = np.asarray(masks_2d, dtype=np.float32)
    if m_arr.ndim == 2:
        m_arr = m_arr[None, :, :]
    g_scores, vis_w = scene.lift_2d_masks_np(camera, m_arr, max_depth=max_depth)

    if floor_z_per_gaussian is not None:
        rel_z = gaussians.means[:, 2] - np.asarray(floor_z_per_gaussian, dtype=np.float32)
    else:
        rel_z = gaussians.means[:, 2]
    fg_band = (rel_z >= height_band_m[0]) & (rel_z <= height_band_m[1]) & (gaussians.opacities >= 0.08)

    obs: list[MaskObservation2D] = []
    emb_arr = np.asarray(embeddings, dtype=np.float32)
    for mi in range(m_arr.shape[0]):
        w_col = g_scores[:, mi]
        hit = (w_col >= min_weight) & fg_band & (w_col >= min_visibility_share * vis_w)
        g_ids = np.flatnonzero(hit).astype(np.int64)
        if len(g_ids) < min_gaussians:
            continue
        g_w = w_col[hit].astype(np.float32)
        pts = gaussians.means[g_ids]
        med = np.median(pts, axis=0)
        core = np.linalg.norm(pts - med[None, :], axis=1) <= core_radius_m
        if int(core.sum()) < min_core_gaussians:
            continue
        if len(np.unique(_voxel_hash(pts[core], voxel_m))) < min_voxels:
            continue
        emb = emb_arr[mi]
        emb_norm = float(np.linalg.norm(emb))
        emb_unit = emb / emb_norm if emb_norm > 1e-8 else emb
        obs.append(
            MaskObservation2D(
                view_id=view_id,
                spot_idx=spot_idx,
                label=str(labels[mi]).strip(),
                score=float(scores[mi]),
                embedding=emb_unit.astype(np.float32),
                gaussian_ids=g_ids[core],
                gaussian_weights=g_w[core],
                mask_index=mi,
            )
        )
    return obs, vis_w


def _graph_components(n_nodes: int, edges: Sequence[tuple[int, int]]) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    visited = [False] * n_nodes
    comps: list[list[int]] = []
    for i in range(n_nodes):
        if visited[i]:
            continue
        visited[i] = True
        q: collections.deque[int] = collections.deque([i])
        comp: list[int] = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        comps.append(comp)
    return comps


def _prune_3d_floaters(pts: np.ndarray, g_arr: np.ndarray, voxel_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep the largest 26-connected 3D voxel component of a candidate cluster."""
    vox = np.floor(pts / voxel_m).astype(np.int64)
    uniq_v, inv_v = np.unique(vox, axis=0, return_inverse=True)
    if len(uniq_v) <= 1:
        return pts, g_arr
    v_map = {tuple(uniq_v[k].tolist()): k for k in range(len(uniq_v))}
    edges: list[tuple[int, int]] = []
    for k, coord in enumerate(uniq_v.tolist()):
        xk, yk, zk = coord
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nb = v_map.get((xk + dx, yk + dy, zk + dz))
                    if nb is not None and nb > k:
                        edges.append((k, nb))
    comps = _graph_components(len(uniq_v), edges)
    if len(comps) <= 1:
        return pts, g_arr
    comp_id_of_vox = np.zeros(len(uniq_v), dtype=np.int64)
    for ci, members in enumerate(comps):
        for m in members:
            comp_id_of_vox[m] = ci
    counts = np.bincount(comp_id_of_vox[inv_v])
    best_ci = int(np.argmax(counts))
    keep = comp_id_of_vox[inv_v] == best_ci
    return pts[keep], g_arr[keep]


def _footprint(c: SegmentedObject3D) -> shapely.Polygon:
    import shapely

    ca, sa = math.cos(c.yaw), math.sin(c.yaw)
    hw, hd = c.width * 0.5, c.depth * 0.5
    return shapely.Polygon([(c.cx + lx * ca - ly * sa, c.cy + lx * sa + ly * ca) for lx, ly in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))])


def fuse_multiview_clusters(
    gaussians: GaussianSet,
    total_visibility: np.ndarray,
    observations: Sequence[MaskObservation2D],
    *,
    floor_z_per_gaussian: np.ndarray | None = None,
    config: ClusterConfig | None = None,
    floor_z_at: Callable[[float, float], float] | None = None,
    on_floor: Callable[[float, float], bool] | None = None,
) -> list[SegmentedObject3D]:
    """Fuse multi-view lifted 2D observations into discrete 3D Gaussian object candidates.

    A candidate needs ``min_views`` views, its minimum-area rectangle centred ``on_floor`` (when given), a span within
    ``max_object_span_m``, and not the shape of a wall slice; of overlapping candidates (footprints sharing more than 52 %
    of the smaller one, floors within 1 m) the one with most views and Gaussians stays. Heights are measured from
    ``floor_z_at`` the box centre, else from the median floor under the candidate's Gaussians.
    """
    cfg = config or ClusterConfig()
    m_tot = len(observations)
    if m_tot == 0:
        return []

    vis_np = np.asarray(total_visibility, dtype=np.float32)
    f_z = np.asarray(floor_z_per_gaussian, dtype=np.float32) if floor_z_per_gaussian is not None else np.zeros(len(gaussians), dtype=np.float32)
    rel_z_all = gaussians.means[:, 2] - f_z

    vox_hash = _voxel_hash(gaussians.means, cfg.voxel_size_m)

    vox_sets = [set(np.unique(vox_hash[o.gaussian_ids]).tolist()) for o in observations]
    centroids = np.array([gaussians.means[o.gaussian_ids].mean(axis=0) for o in observations], dtype=np.float32)

    edges: list[tuple[int, int]] = []
    for i in range(m_tot):
        vi = vox_sets[i]
        if not vi:
            continue
        for j in range(i + 1, m_tot):
            if observations[i].view_id == observations[j].view_id:
                continue
            dist_c = float(np.linalg.norm(centroids[i] - centroids[j]))
            if dist_c > cfg.max_centroid_dist_m:
                continue
            vj = vox_sets[j]
            if not vj:
                continue
            inter = len(vi & vj)
            if inter == 0:
                continue
            iou_3d = inter / float(len(vi) + len(vj) - inter)
            ovl_min = inter / float(min(len(vi), len(vj)))
            sim = float(np.dot(observations[i].embedding, observations[j].embedding))
            if (iou_3d >= cfg.min_iou_3d or (ovl_min >= cfg.min_overlap_coef and dist_c <= 0.95)) and sim >= cfg.min_cosine_sim:
                edges.append((i, j))

    raw_candidates: list[SegmentedObject3D] = []
    cand_counter = 0
    for member_ids in _graph_components(m_tot, edges):
        distinct_views = {observations[m].view_id for m in member_ids}
        if len(distinct_views) < cfg.min_views:
            continue

        g_acc: dict[int, float] = {}
        for m in member_ids:
            obs = observations[m]
            w_scale = 0.5 + obs.score
            for gid, gw in zip(obs.gaussian_ids.tolist(), obs.gaussian_weights.tolist(), strict=True):
                g_acc[gid] = g_acc.get(gid, 0.0) + gw * w_scale

        kept_gids = [gid for gid, wsum in g_acc.items() if wsum >= cfg.min_accum_weight and (wsum / (float(vis_np[gid]) + 1e-4)) >= cfg.min_vis_ratio]
        if len(kept_gids) < cfg.min_gaussians:
            continue

        g_arr = np.asarray(kept_gids, dtype=np.int64)
        pts = gaussians.means[g_arr]
        pts, g_arr = _prune_3d_floaters(pts, g_arr, cfg.core_voxel_size_m)
        if len(g_arr) < (cfg.min_gaussians if cfg.min_core_gaussians is None else cfg.min_core_gaussians):
            continue

        cx, cy, _, _, yaw = min_area_rect(pts[:, :2])
        if on_floor is not None and not on_floor(cx, cy):
            continue
        cx, cy, w, d = percentile_box(pts[:, :2], cx, cy, yaw, cfg.min_box_m)

        fz_center = float(floor_z_at(cx, cy)) if floor_z_at is not None else float(np.median(f_z[g_arr]))
        rel_h = pts[:, 2] - fz_center
        z_min_rel = float(np.percentile(rel_h, 3))
        z_max_rel = float(np.percentile(rel_h, 98))
        height_m = max(cfg.min_height_m, z_max_rel - max(0.0, z_min_rel))
        slice_span, slice_thick, slice_h = cfg.wall_slice_m
        if max(w, d) > cfg.max_object_span_m or (max(w, d) > slice_span and min(w, d) < slice_thick and height_m > slice_h):
            continue

        ca, sa = math.cos(yaw), math.sin(yaw)
        in_xy = (np.abs((gaussians.means[:, 0] - cx) * ca + (gaussians.means[:, 1] - cy) * sa) <= w * 0.45) & (np.abs(-(gaussians.means[:, 0] - cx) * sa + (gaussians.means[:, 1] - cy) * ca) <= d * 0.45) & (gaussians.opacities >= 0.15)
        col_rel_z = rel_z_all[in_xy]
        upper_cnt = int(np.sum((col_rel_z >= cfg.ceiling_band_m[0]) & (col_rel_z <= cfg.ceiling_band_m[1])))
        mid_cnt = int(np.sum((col_rel_z >= 1.20) & (col_rel_z < cfg.ceiling_band_m[0])))
        min_mid = cfg.min_ceiling_column_gaussians if cfg.min_ceiling_mid_gaussians is None else cfg.min_ceiling_mid_gaussians
        reaches_ceil = upper_cnt >= cfg.min_ceiling_column_gaussians and mid_cnt >= min_mid and min(w, d) >= 0.35

        votes: dict[str, float] = {}
        for m in member_ids:
            lbl = observations[m].label
            votes[lbl] = votes.get(lbl, 0.0) + float(observations[m].score)
        sorted_votes = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        top_lbl = sorted_votes[0][0]

        cand_counter += 1
        raw_candidates.append(
            SegmentedObject3D(
                cand_id=f"cand_{cand_counter:03d}",
                num_views=len(distinct_views),
                num_masks=len(member_ids),
                gaussian_ids=g_arr,
                label=top_lbl,
                label_votes={k: round(float(v), 3) for k, v in sorted_votes[:4]},
                cx=round(cx, 4),
                cy=round(cy, 4),
                z_floor=round(fz_center, 4),
                z_min_rel=round(z_min_rel, 4),
                z_max_rel=round(z_max_rel, 4),
                width=round(w, 4),
                depth=round(d, 4),
                height=round(height_m, 4),
                yaw=round(yaw, 4),
                reaches_ceiling=reaches_ceil,
                upper_column_gaussians=upper_cnt,
                member_ids=tuple(sorted(member_ids)),
            )
        )

    raw_candidates.sort(key=lambda c: (c.num_views, len(c.gaussian_ids)), reverse=True)
    deduped: list[SegmentedObject3D] = []
    kept_polys: list[shapely.Polygon] = []
    for cand in raw_candidates:
        poly = _footprint(cand)
        if any(abs(cand.z_floor - prev.z_floor) <= 1.0 and poly.intersection(pp).area > 0.52 * min(poly.area, pp.area) for prev, pp in zip(deduped, kept_polys, strict=True)):
            continue
        deduped.append(cand)
        kept_polys.append(poly)
    return deduped
