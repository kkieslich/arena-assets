"""Steps and steep slopes in a scanned floor, measured on the scan's splat, as straight flights along x or y."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import attrs
import numpy as np
import shapely
import shapely.ops
from numpy.typing import NDArray
from scipy import ndimage
from shapely.geometry.base import BaseGeometry

from arena_assets.impl.scan_floor.grow import BOUNDARY, _retrace, outline_floor
from arena_assets.impl.scan_floor.mesh import WorldMesh, sample_surface
from arena_assets.impl.scan_floor.options import FloorOptions
from arena_assets.impl.scan_floor.raster import Grid, components
from arena_assets.impl.scan_floor.surface import _coarse_floor
from arena_assets.impl.splat_segment.walls import Point2D, WallChain2D

Direction = Literal["+x", "-x", "+y", "-y"]
_UNIT: dict[str, tuple[float, float]] = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
_OPPOSITE: dict[str, Direction] = {"+x": "-x", "-x": "+x", "+y": "-y", "-y": "+y"}
_ON_FLOOR = 0.8
"""Share of a plateau box that lies on the floor: a strip at the floor's edge (a ledge, a plinth) has none beyond."""
_SETTLED = 0.25
"""Along a flight, the floor is still on one of its ends' floors within this share of the change along it."""


@attrs.frozen
class Flight:
    """A straight run of steps, or a slope, that climbs ``rise`` from ``base`` going ``up`` from the middle of its low
    edge (``mouth``) over ``length``, ``width`` wide. ``slope`` is the floor's mean gradient over the whole climb, from
    plateau to plateau."""

    mouth: Point2D
    up: Direction
    length: float
    width: float
    base: float
    rise: float
    slope: float
    risers: int

    def is_ramp(self, options: FloorOptions) -> bool:
        return self.slope <= options.ramp_slope

    @property
    def footprint(self) -> shapely.Polygon:
        ax, ay = _UNIT[self.up]
        lx, ly = -ay * self.width / 2.0, ax * self.width / 2.0
        mx, my = self.mouth
        ex, ey = mx + ax * self.length, my + ay * self.length
        return shapely.Polygon([(mx - lx, my - ly), (ex - lx, ey - ly), (ex + lx, ey + ly), (mx + lx, my + ly)])

    def entry(self, name: str, level: str) -> dict[str, Any]:
        """The world.yaml ``stairs`` entry of a flight robots cannot take: a stair on the level without a floor of its
        own (the scan is the floor), scan boundary sides, out of the zones."""
        return {
            "name": name,
            "mouth": [round(self.mouth[0], 3), round(self.mouth[1], 3)],
            "mouth_side": _OPPOSITE[self.up],
            "size": [round(self.length, 3), round(self.width, 3)],
            "to": level,
            "base": round(self.base, 3),
            "rise": round(self.rise, 3),
            "floor": False,
            "landing_length": 0.0,
            "sides": {"left": {"kind": BOUNDARY}, "right": {"kind": BOUNDARY}},
        }

    def summary(self) -> dict[str, Any]:
        return {"mouth": [round(self.mouth[0], 3), round(self.mouth[1], 3)], "up": self.up, "length": round(self.length, 3), "width": round(self.width, 3), "base": round(self.base, 3), "rise": round(self.rise, 3), "slope": round(self.slope, 3), "risers": self.risers}


def flat_floor_points(means: NDArray[np.floating], covariances: NDArray[np.floating], opacities: NDArray[np.floating], options: FloorOptions) -> NDArray[np.float32]:
    """Centres of the opaque, flat, level Gaussians of a splat: the ones lying on floors and other horizontal surfaces."""
    opaque = opacities >= options.splat_opacity
    w, v = np.linalg.eigh(covariances[opaque])
    thin = np.sqrt(np.maximum(w[:, 0], 0.0)) <= options.splat_thin
    level = np.abs(v[:, 2, 0]) >= options.min_up_cos
    return np.asarray(means[opaque][thin & level], dtype=np.float32)


def find_flights(points: NDArray[np.floating], floor: BaseGeometry, collider: WorldMesh, options: FloorOptions | None = None, *, avoid: BaseGeometry | None = None) -> list[Flight]:
    """The flights in ``floor``: risers where its height (the median of the splat's flat floor ``points`` per cell,
    picked by the collider's coarse floor height) changes by more than ``options.max_lip`` over ``options.step_window``,
    or by more than ``options.ramp_slope`` over ``options.slope_window`` (``_change``), at least ``options.step_run``
    long across (``_risers``). Risers closer than ``options.flight_gap`` along the same axis are one flight. A flight
    joins two floors that go on beyond it at their own heights, and the collider, smoothed as it is, climbs there too
    (``options.plateau``, ``options.ground_share``), by no more than ``options.step_max_rise``. Its sides run to the
    floor's edge when that is within ``options.side_snap``. Nothing is looked for within ``options.reach`` of
    ``avoid`` (the stairs and escalators the world has)."""
    options = options or FloorOptions()
    cell = options.step_cell
    grid = Grid.covering(floor.bounds, cell, 2.0 * options.slope_window)
    inside = grid.fill(floor)
    if avoid is not None and not avoid.is_empty:
        inside &= ~grid.fill(avoid.buffer(options.reach))
    if not inside.any():
        return []
    height, ground = _height(points, grid, inside, collider, options)
    measured = ~np.isnan(height)
    if not measured.any():
        return []
    clear = ndimage.binary_erosion(inside, structure=np.ones((3, 3), dtype=bool), iterations=max(1, round(options.edge_clear / cell)))
    gap = 2 * round(options.flight_gap / cell) + 1
    flights: list[Flight] = []
    for axis in (1, 0):
        change, steps = _change(height, measured, inside, axis, options)
        risers = _risers(change * clear, axis, options)
        line = np.ones((1, gap) if axis == 1 else (gap, 1), dtype=bool)
        closed = np.asarray(ndimage.binary_erosion(ndimage.binary_dilation(risers, structure=line), structure=line, border_value=1), dtype=bool) | risers
        runs, _ = components(closed, np.ones((3, 3), dtype=bool))
        for label, sl in enumerate(ndimage.find_objects(runs), start=1):
            if sl is None:
                continue
            edges = _riser_span(risers[sl] & (runs[sl] == label), steps[sl], axis, options)
            flight = _flight(height, measured, ground, inside, sl, (sl[axis].start + edges[0], sl[axis].start + edges[1]), axis, grid, options)
            if flight is not None:
                flights.append(flight)
    return _distinct(flights)


def _height(points: NDArray[np.floating], grid: Grid, inside: NDArray[np.bool_], collider: WorldMesh, options: FloorOptions) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per floor cell, the median height of the splat's floor points and of the collider's floor surface, each where
    it has any within ``options.prior_reach`` of the collider's coarse floor height (NaN elsewhere)."""
    bounds = (grid.x0, grid.y0, grid.x0 + grid.width * grid.res, grid.y0 + grid.height * grid.res)
    samples = sample_surface(collider, grid.res / 2.0, options.min_up_cos, bounds)
    up = np.asarray(samples.points[samples.up], dtype=np.float64)
    idx, on = grid.index(up[:, :2])
    prior = _coarse_floor(grid, idx[on], up[on, 2], inside, options).ravel()
    return _cell_median(grid, np.asarray(points, dtype=np.float64), prior, inside, options), _cell_median(grid, up, prior, inside, options)


def _cell_median(grid: Grid, points: NDArray[np.float64], prior: NDArray[np.float64], inside: NDArray[np.bool_], options: FloorOptions) -> NDArray[np.float32]:
    idx, on = grid.index(points[:, :2])
    idx, z = idx[on], points[on, 2]
    keep = inside.ravel()[idx] & (np.abs(z - prior[idx]) <= options.prior_reach)
    idx, z = idx[keep], z[keep]
    flat = np.full(grid.width * grid.height, np.nan, dtype=np.float32)
    if len(idx):
        order = np.lexsort((z, idx))
        idx, z = idx[order], z[order]
        cells, start, count = np.unique(idx, return_index=True, return_counts=True)
        flat[cells] = z[start + count // 2]
    return flat.reshape(grid.shape)


def _box_mean(height: NDArray[np.float32], measured: NDArray[np.bool_], inside: NDArray[np.bool_], along: int, across: int, axis: int) -> NDArray[np.float32]:
    """Mean measured floor height over a box ``along`` x ``across`` cells round each cell; NaN where the box is less
    than half on the floor or holds fewer than ``along`` measured cells."""
    size = (across, along) if axis == 1 else (along, across)
    weight = (measured & inside).astype(np.float32)
    total = _box(np.where(weight > 0, height, 0.0).astype(np.float32), size)
    count = _box(weight, size)
    floor = _box(inside.astype(np.float32), size)
    cells = float(along * across)
    with np.errstate(all="ignore"):
        mean = total / count
    return np.where((floor >= 0.5) & (count * cells >= along - 0.5), mean, np.nan).astype(np.float32)


def _shifted(a: NDArray[Any], k: int, axis: int, fill: float | bool) -> NDArray[Any]:
    """``a`` moved by ``k`` cells along ``axis`` (``out[i] = a[i + k]``), ``fill`` where that falls off the grid."""
    out = np.full_like(a, fill)
    n = a.shape[axis]
    if abs(k) >= n:
        return out
    src = [slice(None)] * a.ndim
    dst = [slice(None)] * a.ndim
    src[axis] = slice(max(k, 0), n + min(k, 0))
    dst[axis] = slice(max(-k, 0), n - max(k, 0))
    out[tuple(dst)] = a[tuple(src)]
    return out


def _change(height: NDArray[np.float32], measured: NDArray[np.bool_], inside: NDArray[np.bool_], axis: int, options: FloorOptions) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """The floor height change along ``axis`` at each cell, from the mean measured heights of boxes about
    ``step_run / 2`` wide on either side: near ones with centres ``step_window`` apart, far ones ``slope_window``
    apart. A step changes over ``max_lip`` between the near boxes, a slope steeper than ``ramp_slope`` between the
    far ones. Either way the far boxes lie on the floor and the floor keeps on beyond the near boxes as it went (a
    raised strip at the floor's edge, the foot of a face, is no step). 0 elsewhere; and where it is a step."""
    cell = options.step_cell
    across = 2 * round(options.step_run / 4.0 / cell) + 1
    k_near = max(2, round(options.step_window / 2.0 / cell))
    k_far = max(k_near + 2, round(options.slope_window / 2.0 / cell))
    mean = _box_mean(height, measured, inside, 2 * (k_near // 2) + 1, across, axis)
    ahead_n, behind_n = _shifted(mean, k_near, axis, np.nan), _shifted(mean, -k_near, axis, np.nan)
    ahead_f, behind_f = _shifted(mean, k_far, axis, np.nan), _shifted(mean, -k_far, axis, np.nan)
    step = ahead_n - behind_n
    slope = ahead_f - behind_f
    way = np.sign(np.where(np.abs(step) > options.max_lip, step, slope))
    with np.errstate(invalid="ignore"):
        keeps_on = (way * (ahead_f - ahead_n) >= -options.max_lip / 2.0) & (way * (behind_n - behind_f) >= -options.max_lip / 2.0)
        is_step = np.abs(step) > options.max_lip
        is_slope = (np.abs(slope) > max(options.max_lip, options.ramp_slope * 2.0 * k_far * cell)) & (np.sign(step) == way)
    hit = inside & keeps_on & (is_step | is_slope)
    return np.where(hit, np.where(is_step, step, slope), 0.0).astype(np.float32), hit & is_step


def _box(values: NDArray[np.float32], size: tuple[int, int]) -> NDArray[np.float32]:
    """The mean of ``values`` over a ``size`` box round each cell, zero beyond the grid."""
    rows = ndimage.uniform_filter1d(values, size[0], axis=0, mode="constant")
    return np.asarray(ndimage.uniform_filter1d(rows, size[1], axis=1, mode="constant"), dtype=np.float32)


def _risers(change: NDArray[np.floating], axis: int, options: FloorOptions) -> NDArray[np.bool_]:
    """The cells of ``change`` that form risers: lines across ``axis`` at least ``step_run`` long with few gaps, the
    floor climbing the same way along all of it."""
    labels, count = components(change != 0, np.ones((3, 3), dtype=bool))
    keep = np.zeros(count + 1, dtype=bool)
    across = 1 - axis
    for label, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        part = labels[sl] == label
        rows = part.any(axis=axis)
        extent = sl[across].stop - sl[across].start
        dz = change[sl][part]
        same_way = max(np.mean(dz > 0), np.mean(dz < 0))
        keep[label] = rows.sum() * options.step_cell >= options.step_run and rows.sum() >= options.riser_cover * extent and same_way >= options.riser_cover
    return keep[labels]


def _riser_span(run: NDArray[np.bool_], steps: NDArray[np.bool_], axis: int, options: FloorOptions) -> tuple[float, float]:
    """Along ``axis``, the cells (from, to, in the run's box) a run's risers stand on: its step cells, or else all its
    cells, less the half distance of the boxes that found them on either side."""
    cells = run & steps if (run & steps).any() else run
    k = round((options.step_window if (run & steps).any() else options.slope_window) / 2.0 / options.step_cell)
    along = np.flatnonzero(cells.any(axis=1 - axis))
    lo, hi = float(along[0] + k), float(along[-1] + 1 - k)
    if hi <= lo:
        mid = (along[0] + along[-1] + 1) / 2.0
        lo, hi = mid - 0.5, mid + 0.5
    return lo, hi


def _flight(
    height: NDArray[np.float32],
    measured: NDArray[np.bool_],
    ground: NDArray[np.float32],
    inside: NDArray[np.bool_],
    sl: tuple[slice, slice],
    span: tuple[float, float],
    axis: int,
    grid: Grid,
    options: FloorOptions,
) -> Flight | None:
    """The flight of one run of risers (box ``sl``, standing on cells ``span`` along ``axis``), if it joins two floors."""
    cell = options.step_cell
    across_axis = 1 - axis
    plateau = round(options.plateau / cell)
    a0, a1 = max(sl[axis].start - plateau, 0), min(sl[axis].stop + plateau, inside.shape[axis])
    c0, c1 = sl[across_axis].start, sl[across_axis].stop
    take = [slice(None), slice(None)]
    take[axis], take[across_axis] = slice(a0, a1), slice(c0, c1)
    # Only floor that reaches the risers along its own row counts: beyond a gap (a wall, a hole) lies another floor.
    reach = _reaching(np.moveaxis(inside[tuple(take)], axis, 0), round((span[0] + span[1]) / 2.0) - a0)
    reaching = np.zeros_like(inside)
    reaching[tuple(take)] = np.moveaxis(reach, 0, axis)
    sub = np.where(reaching[tuple(take)], height[tuple(take)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        profile = np.nanmedian(sub, axis=across_axis)
    known = ~np.isnan(profile)
    if known[: int(span[0]) - a0].sum() < plateau or known[int(np.ceil(span[1])) - a0 :].sum() < plateau:
        return None
    profile = np.interp(np.arange(len(profile)), np.flatnonzero(known), profile[known])
    start_h, end_h = float(np.median(profile[:plateau])), float(np.median(profile[-plateau:]))
    change = abs(end_h - start_h)
    # A step breaks the floor: the two floors, each carried on at its own gradient to the middle of the risers, must
    # differ there. Across an even slope they meet, however far apart they are.
    if _jump(profile, plateau, (span[0] + span[1]) / 2.0 - a0) <= options.max_lip:
        return None
    settled = max(options.max_lip / 2.0, _SETTLED * change)
    off_start = np.flatnonzero(np.abs(profile - start_h) > settled)
    off_end = np.flatnonzero(np.abs(profile - end_h) > settled)
    first, last = sorted((int(off_start[0]), int(off_end[-1])))
    # The mean gradient from the last cell on the low plateau to the first on the high one (within half a lip of their
    # heights): a ramp's slope, also across the landings of a flight of steps (the length below is cut to the risers).
    near = options.max_lip / 2.0
    i0 = max(int(np.flatnonzero(np.abs(profile - start_h) > near)[0]) - 1, 0)
    i1 = min(int(np.flatnonzero(np.abs(profile - end_h) > near)[-1]) + 1, len(profile) - 1)
    slope = abs(float(profile[i1] - profile[i0])) / ((i1 - i0) * cell) if i1 > i0 else np.inf
    lo, hi = max(a0 + first - 0.5, span[0]), min(a0 + last + 1.5, span[1])
    if hi <= lo:
        lo, hi = span
    if (hi - lo) * cell < options.step_min_length:
        pad = (options.step_min_length / cell - (hi - lo)) / 2.0
        lo, hi = lo - pad, hi + pad
    big = np.abs(np.diff(profile[max(first - 1, 0) : last + 2])) > options.max_lip / 2.0
    risers = int(np.count_nonzero(big[1:] & ~big[:-1]) + (1 if len(big) and big[0] else 0))

    lo_cell, hi_cell = int(np.floor(lo)), int(np.ceil(hi))
    held = _held_rows(height, measured, ground, reaching, axis, (lo_cell, hi_cell), (c0, c1), options)
    if held is None:
        return None
    (c0, c1), base, rise, up_positive = held
    if rise < options.plateau_share * change or rise > options.step_max_rise:
        return None

    band = [slice(None), slice(None)]
    band[axis] = slice(lo_cell, hi_cell)
    full = inside[tuple(band)].all(axis=axis)
    side_lo, side_hi = float(c0), float(c1)
    snap = round(options.side_snap / cell)
    edge = next((c for c in range(c0 - 1, max(c0 - snap, 0) - 1, -1) if not full[c]), None)
    if edge is not None:
        side_lo = float(max(edge - 1, 0))
    edge = next((c for c in range(c1, min(c1 + snap, len(full))) if not full[c]), None)
    if edge is not None:
        side_hi = float(min(edge + 2, len(full)))

    start = lo if up_positive else hi
    origin = (grid.x0, grid.y0)
    along0 = origin[1 - axis] + start * cell
    across_mid = origin[axis] + (side_lo + side_hi) / 2.0 * cell
    mouth = (along0, across_mid) if axis == 1 else (across_mid, along0)
    up: Direction = ("+x" if up_positive else "-x") if axis == 1 else ("+y" if up_positive else "-y")
    return Flight(mouth=(float(mouth[0]), float(mouth[1])), up=up, length=float((hi - lo) * cell), width=float((side_hi - side_lo) * cell), base=base, rise=rise, slope=float(slope), risers=max(risers, 1))


def _reaching(floor: NDArray[np.bool_], at: int) -> NDArray[np.bool_]:
    """The cells of ``floor`` (along x across) joined to cell ``at`` along their own column without a gap."""
    gaps = np.cumsum(~floor, axis=0)
    at = min(max(at, 0), len(floor) - 1)
    return floor & floor[at] & (gaps == gaps[at])


def _jump(profile: NDArray[np.floating], plateau: int, at: float) -> float:
    """How far the lines fitted to the first and the last ``plateau`` cells of ``profile`` lie apart at cell ``at``."""
    cells = np.arange(len(profile), dtype=float)
    low = np.polyfit(cells[:plateau], profile[:plateau], 1)
    high = np.polyfit(cells[-plateau:], profile[-plateau:], 1)
    return abs(float(np.polyval(high, at) - np.polyval(low, at)))


def _held_rows(
    height: NDArray[np.float32],
    measured: NDArray[np.bool_],
    ground: NDArray[np.float32],
    inside: NDArray[np.bool_],
    axis: int,
    along: tuple[int, int],
    across: tuple[int, int],
    options: FloorOptions,
) -> tuple[tuple[int, int], float, float, bool] | None:
    """Where across a flight (cells ``along`` it, rows ``across``) it joins two floors: for each row, in a band three
    rows wide, the median splat height over ``options.plateau`` before and after it, each box mostly on the floor,
    differs by more than ``max_lip``, and the collider climbs the same way by ``ground_share`` of that. The longest
    stretch of such rows climbing the most common way (gaps of two rows bridged), at least ``step_run`` long, with the
    median base and rise over it and whether it climbs along the axis."""
    plateau = round(options.plateau / options.step_cell)
    lo, hi = along
    before, after = slice(max(lo - plateau, 0), lo), slice(hi, hi + plateau)
    has_ground = ~np.isnan(ground)
    rows: list[tuple[int, float, float]] = []
    for r in range(*across):
        band = slice(max(r - 1, 0), r + 2)
        b = _median(height, measured, inside, axis, before, band)
        a = _median(height, measured, inside, axis, after, band)
        gb = _median(ground, has_ground, inside, axis, before, band)
        ga = _median(ground, has_ground, inside, axis, after, band)
        if b is None or a is None or gb is None or ga is None or abs(a - b) <= options.max_lip or (ga - gb) * np.sign(a - b) < options.ground_share * abs(a - b):
            continue
        rows.append((r, b, a))
    if not rows:
        return None
    way = np.sign(np.median([a - b for _, b, a in rows]))
    rows = [row for row in rows if np.sign(row[2] - row[1]) == way]
    spans: list[list[tuple[int, float, float]]] = []
    for row in rows:
        if spans and row[0] - spans[-1][-1][0] <= 3:
            spans[-1].append(row)
        else:
            spans.append([row])
    span = max(spans, key=lambda sp: sp[-1][0] - sp[0][0])
    if (span[-1][0] - span[0][0] + 1) * options.step_cell < options.step_run:
        return None
    base = float(np.median([min(b, a) for _, b, a in span]))
    rise = float(np.median([abs(a - b) for _, b, a in span]))
    return (span[0][0], span[-1][0] + 1), base, rise, bool(way > 0)


def _median(height: NDArray[np.float32], measured: NDArray[np.bool_], inside: NDArray[np.bool_], axis: int, along: slice, across: slice) -> float | None:
    """Median measured floor height over a box, if most of it (``_ON_FLOOR``) is floor and a tenth of it measured."""
    box = [slice(None), slice(None)]
    box[axis], box[1 - axis] = along, across
    on, seen = inside[tuple(box)], (measured & inside)[tuple(box)]
    if on.size == 0 or on.mean() < _ON_FLOOR or seen.mean() < 0.1:
        return None
    return float(np.median(height[tuple(box)][seen]))


def _distinct(flights: Sequence[Flight]) -> list[Flight]:
    """The flights, widest first, without those mostly under a wider one (a riser at an angle shows along both axes)."""
    out: list[Flight] = []
    for flight in sorted(flights, key=lambda f: -f.width):
        fp = flight.footprint
        if all(fp.intersection(o.footprint).area < 0.5 * fp.area for o in out):
            out.append(flight)
    return out


@attrs.frozen
class FlightCut:
    """A level's zones and walls with its flights cut out of the floor."""

    zones: tuple[tuple[int, tuple[Point2D, ...]], ...]
    """Each piece left of a zone, with the index of the zone it is part of, in zone order, the largest piece first. A
    flight inside a zone splits it across the flight (a zone has no holes)."""
    walls: tuple[WallChain2D, ...]
    floor: BaseGeometry


def cut_flights(zones: Sequence[Sequence[Point2D]], walls: Sequence[WallChain2D], flights: Sequence[Flight], options: FloorOptions | None = None) -> FlightCut:
    """Cut the ``flights`` robots cannot take (steeper than ``options.ramp_slope``) out of the floor the closed boundary
    loops outline and out of the ``zones``; pieces under ``options.post_area`` go. Ramps stay floor."""
    options = options or FloorOptions()
    flights = [f for f in flights if not f.is_ramp(options)]
    shell = [w for w in walls if w.kind == BOUNDARY and w.closed and len(w.path) >= 3]
    other = [w for w in walls if w not in shell]
    cut = shapely.union_all([f.footprint for f in flights])
    floor0 = outline_floor(shell)
    floor1 = _pieces(shapely.difference(floor0, cut), options.post_area)
    out: list[tuple[int, tuple[Point2D, ...]]] = []
    for i, ring in enumerate(zones):
        zone = shapely.make_valid(shapely.Polygon(ring))
        if not zone.intersects(cut):
            out.append((i, tuple(ring)))
            continue
        parts = sorted((q for part in shapely.get_parts(_pieces(shapely.difference(zone, cut), options.post_area)) for q in _without_holes(part, options.post_area)), key=lambda p: -p.area)
        out.extend((i, tuple((float(x), float(y)) for x, y in list(p.exterior.coords)[:-1])) for p in parts)
    walls1 = _retrace(shell, floor0, floor1) + other
    return FlightCut(zones=tuple(out), walls=tuple(walls1), floor=floor1)


def _without_holes(poly: shapely.Polygon, min_area: float) -> list[shapely.Polygon]:
    """``poly`` as polygons without holes (a zone has none): split along a line across each hole, pieces under
    ``min_area`` dropped."""
    out: list[shapely.Polygon] = []
    todo = [poly]
    while todo:
        part = todo.pop()
        if not part.interiors:
            out.append(part)
            continue
        x = shapely.Polygon(part.interiors[0]).representative_point().x
        _, y0, _, y1 = part.bounds
        halves = shapely.ops.split(part, shapely.LineString([(x, y0 - 1.0), (x, y1 + 1.0)]))
        todo.extend(g for g in shapely.get_parts(halves) if isinstance(g, shapely.Polygon) and g.area >= min_area)
    return out


def _pieces(geom: BaseGeometry, min_area: float) -> BaseGeometry:
    parts = [p for p in shapely.get_parts(shapely.set_precision(shapely.make_valid(geom), 1e-3)) if isinstance(p, shapely.Polygon) and p.area >= min_area]
    return shapely.union_all(parts) if parts else shapely.Polygon()
