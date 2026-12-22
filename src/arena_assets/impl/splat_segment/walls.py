"""Watertight flattening of carved-object protrusions in 2D scan_boundary wall contours."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

Point2D = tuple[float, float]
_DEFAULT_TARGET_KINDS: frozenset[str] = frozenset({"scan_boundary"})


@dataclass(frozen=True)
class CarvedFootprint2D:
    """Oriented 2D bounding box of a 3DGS object carved out of a scene scan."""

    name: str
    cx: float
    cy: float
    width: float
    depth: float
    yaw: float = 0.0
    local_offset_x: float = 0.0
    local_offset_y: float = 0.0

    def half_extents(self, margin: float) -> tuple[float, float]:
        """Half-width and half-depth expanded by ``margin`` meters."""
        return (
            0.5 * max(0.0, self.width) + margin,
            0.5 * max(0.0, self.depth) + margin,
        )

    def diagonal(self, margin: float) -> float:
        """Expanded OBB diagonal length in meters."""
        hx, hy = self.half_extents(margin)
        return 2.0 * math.hypot(hx, hy)

    def corners(self, margin: float = 0.0) -> tuple[Point2D, ...]:
        """The OBB's corners in the world frame, expanded by ``margin`` meters, counter-clockwise."""
        hx, hy = self.half_extents(margin)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        local = ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        return tuple((self.cx + c * (lx + self.local_offset_x) - s * (ly + self.local_offset_y), self.cy + s * (lx + self.local_offset_x) + c * (ly + self.local_offset_y)) for lx, ly in local)


@dataclass(frozen=True)
class WallChain2D:
    """2D polyline or closed polygon ring representing a world wall contour."""

    path: tuple[Point2D, ...]
    closed: bool = True
    kind: str = "scan_boundary"


@dataclass(frozen=True)
class WallFlattenReport:
    """Result of flattening carved-object protrusions across a level's wall contours."""

    walls: tuple[WallChain2D, ...]
    dropped_loops: int
    flattened_bulges: int
    changed: tuple[tuple[WallChain2D, WallChain2D | None], ...] = ()
    """Each wall that changed, before and after (``None`` when it was dropped)."""


def _world_to_obb_local(pt: Point2D, obb: CarvedFootprint2D) -> Point2D:
    dx = pt[0] - obb.cx
    dy = pt[1] - obb.cy
    c = math.cos(-obb.yaw)
    s = math.sin(-obb.yaw)
    lx = c * dx - s * dy - obb.local_offset_x
    ly = s * dx + c * dy - obb.local_offset_y
    return (lx, ly)


def point_in_obb(pt: Point2D, obb: CarvedFootprint2D, *, margin: float = 0.14) -> bool:
    """Return True if ``pt`` lies inside (or on the boundary of) ``obb`` expanded by ``margin``."""
    lx, ly = _world_to_obb_local(pt, obb)
    hx, hy = obb.half_extents(margin)
    return abs(lx) <= hx + 1e-9 and abs(ly) <= hy + 1e-9


def clip_segment_outside_obb(
    p0: Point2D,
    p1: Point2D,
    obb: CarvedFootprint2D,
    *,
    margin: float = 0.14,
) -> list[tuple[Point2D, Point2D]]:
    """Return the 0, 1, or 2 sub-segments of ``(p0, p1)`` lying outside the expanded OBB."""
    l0 = _world_to_obb_local(p0, obb)
    l1 = _world_to_obb_local(p1, obb)
    hx, hy = obb.half_extents(margin)
    dx = l1[0] - l0[0]
    dy = l1[1] - l0[1]

    t0 = 0.0
    t1 = 1.0
    checks = (
        (-dx, l0[0] + hx),
        (dx, hx - l0[0]),
        (-dy, l0[1] + hy),
        (dy, hy - l0[1]),
    )
    for p_val, q_val in checks:
        if abs(p_val) <= 1e-12:
            if q_val < 0.0:
                return [(p0, p1)]
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1:
                    return [(p0, p1)]
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return [(p0, p1)]
                if r < t1:
                    t1 = r

    if t1 - t0 <= 1e-9:
        return [(p0, p1)]

    out: list[tuple[Point2D, Point2D]] = []
    wx = p1[0] - p0[0]
    wy = p1[1] - p0[1]
    if t0 > 1e-7:
        p_enter: Point2D = (p0[0] + t0 * wx, p0[1] + t0 * wy)
        if math.hypot(p_enter[0] - p0[0], p_enter[1] - p0[1]) > 1e-6:
            out.append((p0, p_enter))
    if t1 < 1.0 - 1e-7:
        p_exit: Point2D = (p0[0] + t1 * wx, p0[1] + t1 * wy)
        if math.hypot(p1[0] - p_exit[0], p1[1] - p_exit[1]) > 1e-6:
            out.append((p_exit, p1))
    return out


def _dedup_points(pts: Sequence[Point2D], *, tol: float = 1e-5) -> list[Point2D]:
    cleaned: list[Point2D] = []
    for pt in pts:
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > tol:
            cleaned.append((round(pt[0], 4), round(pt[1], 4)))
    return cleaned


def _polygon_area_abs(ring: Sequence[Point2D]) -> float:
    if len(ring) < 3:
        return 0.0
    acc = 0.0
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * abs(acc)


def _polyline_length(pts: Sequence[Point2D], *, closed: bool) -> float:
    if len(pts) < 2:
        return 0.0
    total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:], strict=False))
    if closed:
        total += math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
    return total


def _flatten_single_chain_against_obb(
    chain: WallChain2D,
    obb: CarvedFootprint2D,
    *,
    margin: float,
    max_extra_chord: float,
) -> tuple[WallChain2D | None, bool]:
    pts = list(chain.path)
    if len(pts) >= 2 and chain.closed and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 1e-5:
        _ = pts.pop()
    if len(pts) < (3 if chain.closed else 2):
        return (chain, False)

    hx, hy = obb.half_extents(margin)
    reach = math.hypot(hx, hy) + 0.05
    if all(abs(p[0] - obb.cx) > reach and abs(p[1] - obb.cy) > reach for p in pts):
        # Still check segment bounding boxes in case a long segment crosses the OBB without a vertex nearby.
        any_overlap = False
        n_pts = len(pts)
        seg_count = n_pts if chain.closed else n_pts - 1
        for idx in range(seg_count):
            a = pts[idx]
            b = pts[(idx + 1) % n_pts]
            if min(a[0], b[0]) <= obb.cx + reach and max(a[0], b[0]) >= obb.cx - reach and min(a[1], b[1]) <= obb.cy + reach and max(a[1], b[1]) >= obb.cy - reach:
                any_overlap = True
                break
        if not any_overlap:
            return (chain, False)

    max_chord = obb.diagonal(margin) + max_extra_chord

    if chain.closed:
        outside_idx = next(
            (i for i, p in enumerate(pts) if not point_in_obb(p, obb, margin=margin)),
            None,
        )
        if outside_idx is None:
            # Entire closed ring sits inside the carved object OBB -> drop detached furniture island.
            return (None, True)

        rotated = pts[outside_idx:] + pts[:outside_idx]
        cycle = rotated + [rotated[0]]

        subchains: list[list[Point2D]] = []
        gap_arcs: list[list[Point2D]] = []
        current: list[Point2D] = []
        current_gap: list[Point2D] = []
        clipped_any = False

        for idx in range(len(cycle) - 1):
            a = cycle[idx]
            b = cycle[idx + 1]
            pieces = clip_segment_outside_obb(a, b, obb, margin=margin)
            if len(pieces) == 1 and math.hypot(pieces[0][0][0] - a[0], pieces[0][0][1] - a[1]) <= 1e-6 and math.hypot(pieces[0][1][0] - b[0], pieces[0][1][1] - b[1]) <= 1e-6:
                if not current:
                    if current_gap:
                        current_gap.append(a)
                        gap_arcs.append(current_gap)
                        current_gap = []
                    current = [a, b]
                else:
                    current.append(b)
                continue

            clipped_any = True
            if not pieces:
                current_gap.append(b)
                continue

            for seg_a, seg_b in pieces:
                seg_starts_at_a = math.hypot(seg_a[0] - a[0], seg_a[1] - a[1]) <= 1e-6
                if seg_starts_at_a:
                    if not current:
                        current = [seg_a, seg_b]
                    else:
                        current.append(seg_b)
                    subchains.append(current)
                    current = []
                    current_gap = [seg_b, b]
                else:
                    if current:
                        subchains.append(current)
                        current = []
                    current_gap.append(seg_a)
                    gap_arcs.append(current_gap)
                    current_gap = []
                    current = [seg_a, seg_b]

        if current:
            subchains.append(current)

        if not clipped_any or len(subchains) <= 1:
            return (chain, False)

        merged: list[Point2D] = list(subchains[0])
        bridged_any = False
        for gap_idx in range(len(subchains) - 1):
            next_sub = subchains[gap_idx + 1]
            p_enter = merged[-1]
            p_exit = next_sub[0]
            chord_len = math.hypot(p_exit[0] - p_enter[0], p_exit[1] - p_enter[1])
            if chord_len <= max_chord:
                merged.extend(next_sub)
                bridged_any = True
            else:
                arc = gap_arcs[gap_idx] if gap_idx < len(gap_arcs) else []
                merged.extend(arc)
                merged.extend(next_sub)

        if not bridged_any:
            return (chain, False)

        dedup = _dedup_points(merged)
        if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= 1e-4:
            _ = dedup.pop()
        if len(dedup) < 3 or (_polygon_area_abs(dedup) < 0.015 and _polyline_length(dedup, closed=True) < 0.45):
            return (None, True)
        return (WallChain2D(path=tuple(dedup), closed=True, kind=chain.kind), True)

    # Open chain: only bridge strictly interior excursions so terminal T-junction endpoints stay anchored.
    if all(point_in_obb(p, obb, margin=margin) for p in pts) and _polyline_length(pts, closed=False) <= max_chord:
        return (None, True)

    subchains_open: list[list[Point2D]] = []
    current_open: list[Point2D] = []
    clipped_open = False
    for idx in range(len(pts) - 1):
        a = pts[idx]
        b = pts[idx + 1]
        pieces = clip_segment_outside_obb(a, b, obb, margin=margin)
        if len(pieces) == 1 and math.hypot(pieces[0][0][0] - a[0], pieces[0][0][1] - a[1]) <= 1e-6 and math.hypot(pieces[0][1][0] - b[0], pieces[0][1][1] - b[1]) <= 1e-6:
            if not current_open:
                current_open = [a, b]
            else:
                current_open.append(b)
            continue
        clipped_open = True
        for seg_a, seg_b in pieces:
            seg_starts_at_a = math.hypot(seg_a[0] - a[0], seg_a[1] - a[1]) <= 1e-6
            if seg_starts_at_a:
                if not current_open:
                    current_open = [seg_a, seg_b]
                else:
                    current_open.append(seg_b)
                subchains_open.append(current_open)
                current_open = []
            else:
                if current_open:
                    subchains_open.append(current_open)
                current_open = [seg_a, seg_b]
    if current_open:
        subchains_open.append(current_open)

    if not clipped_open or len(subchains_open) < 2:
        return (chain, False)
    if point_in_obb(pts[0], obb, margin=margin) or point_in_obb(pts[-1], obb, margin=margin):
        return (chain, False)

    merged_open: list[Point2D] = list(subchains_open[0])
    for next_sub in subchains_open[1:]:
        if math.hypot(next_sub[0][0] - merged_open[-1][0], next_sub[0][1] - merged_open[-1][1]) <= max_chord:
            merged_open.extend(next_sub)
        else:
            return (chain, False)
    dedup_open = _dedup_points(merged_open)
    if len(dedup_open) < 2:
        return (None, True)
    return (WallChain2D(path=tuple(dedup_open), closed=False, kind=chain.kind), True)


def flatten_carved_wall_protrusions(
    walls: Sequence[WallChain2D],
    footprints: Sequence[CarvedFootprint2D],
    *,
    margin: float = 0.14,
    max_extra_chord: float = 0.45,
    target_kinds: frozenset[str] = _DEFAULT_TARGET_KINDS,
) -> WallFlattenReport:
    """Flatten interior wall protrusions around carved 3DGS objects while preserving closed watertightness."""
    dropped = 0
    flattened = 0
    result: list[WallChain2D] = []
    edits: list[tuple[WallChain2D, WallChain2D | None]] = []

    for wall in walls:
        if wall.kind not in target_kinds:
            result.append(wall)
            continue
        cur: WallChain2D | None = wall
        for obb in footprints:
            if cur is None:
                break
            nxt, changed = _flatten_single_chain_against_obb(
                cur,
                obb,
                margin=margin,
                max_extra_chord=max_extra_chord,
            )
            if changed:
                if nxt is None:
                    dropped += 1
                else:
                    flattened += 1
            cur = nxt
        if cur is not None:
            result.append(cur)
        if cur != wall:
            edits.append((wall, cur))

    return WallFlattenReport(walls=tuple(result), dropped_loops=dropped, flattened_bulges=flattened, changed=tuple(edits))


def grow_zones_over_flattened_walls(
    zones: Sequence[Sequence[Point2D]],
    changed: Sequence[tuple[WallChain2D, WallChain2D | None]],
    *,
    min_area_m2: float = 1e-4,
) -> tuple[list[list[Point2D]], float]:
    """Zone polygons grown over the floor that flattened walls freed, and the area added; the other zones as given.

    A freed pocket is the area between a wall before and after flattening (the bulge it had around a carved object).
    The part of it outside every zone joins the zone it shares the longest edge with, so the zones and the walls keep
    describing the same walkable floor and a map rendered from them shows it free. A pocket that touches no zone is
    left out.
    """
    import shapely

    polys = [shapely.make_valid(shapely.Polygon(z)) if len(z) >= 3 else shapely.Polygon() for z in zones]
    grown_ids: set[int] = set()
    added = 0.0
    for before, after in changed:
        pockets = _freed_pockets(before, after)
        for pocket in shapely.get_parts(pockets):
            covered = shapely.union_all([p for p in polys if not p.is_empty])
            outside = shapely.difference(pocket, covered) if not covered.is_empty else pocket
            if outside.area < min_area_m2:
                continue
            edge = [shapely.intersection(outside.boundary, p.buffer(1e-3)).length if not p.is_empty else 0.0 for p in polys]
            best = max(range(len(polys)), key=lambda i: edge[i], default=None)
            if best is None or edge[best] <= 1e-6:
                continue
            grown = shapely.union(polys[best], outside.buffer(1e-6)).buffer(-1e-6)
            if isinstance(grown, shapely.MultiPolygon):
                grown = max(grown.geoms, key=lambda g: g.area)
            if isinstance(grown, shapely.Polygon) and not grown.is_empty:
                added += grown.area - polys[best].area
                polys[best] = grown
                grown_ids.add(best)
    out: list[list[Point2D]] = []
    for i, (p, zone) in enumerate(zip(polys, zones, strict=True)):
        if i in grown_ids and isinstance(p, shapely.Polygon):
            ring = shapely.remove_repeated_points(shapely.set_precision(p, 1e-4)).exterior
            out.append([(float(x), float(y)) for x, y in list(ring.coords)[:-1]])
        else:
            out.append([(float(x), float(y)) for x, y in zone])
    return out, added


def _freed_pockets(before: WallChain2D, after: WallChain2D | None) -> BaseGeometry:
    """The area between a wall before and after flattening: the symmetric difference of the rings for a closed wall,
    the faces the two polylines enclose for an open one, the whole ring for a dropped closed wall."""
    import shapely

    if before.closed and len(before.path) >= 3:
        ring_before = shapely.make_valid(shapely.Polygon(before.path))
        if after is None or len(after.path) < 3:
            return ring_before
        return shapely.symmetric_difference(ring_before, shapely.make_valid(shapely.Polygon(after.path)))
    lines = [shapely.LineString(before.path)] if len(before.path) >= 2 else []
    if after is not None and len(after.path) >= 2:
        lines.append(shapely.LineString(after.path))
    if not lines:
        return shapely.GeometryCollection()
    return shapely.union_all(list(shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(lines))))))


def rasterize_wall_strokes_mask(
    walls: Sequence[WallChain2D],
    *,
    origin_xy: Point2D,
    resolution: float,
    width_px: int,
    height_px: int,
) -> NDArray[np.bool_]:
    """Rasterize 1-pixel wall strokes onto a ``(height_px, width_px)`` top-down occupancy mask."""
    mask = np.zeros((height_px, width_px), dtype=np.bool_)
    ox, oy = origin_xy
    inv_res = 1.0 / resolution

    for wall in walls:
        pts = list(wall.path)
        if len(pts) < 2:
            continue
        segs = list(zip(pts, pts[1:], strict=False))
        if wall.closed:
            segs.append((pts[-1], pts[0]))
        for a, b in segs:
            c0 = (a[0] - ox) * inv_res
            r0 = height_px - 1.0 - (a[1] - oy) * inv_res
            c1 = (b[0] - ox) * inv_res
            r1 = height_px - 1.0 - (b[1] - oy) * inv_res
            steps = max(1, int(math.ceil(max(abs(c1 - c0), abs(r1 - r0)) * 2.0)))
            ts = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
            cols = np.rint(c0 + ts * (c1 - c0)).astype(np.int64)
            rows = np.rint(r0 + ts * (r1 - r0)).astype(np.int64)
            valid = (cols >= 0) & (cols < width_px) & (rows >= 0) & (rows < height_px)
            mask[rows[valid], cols[valid]] = True

    return mask
