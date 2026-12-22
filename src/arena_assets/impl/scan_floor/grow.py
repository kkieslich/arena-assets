"""Grow a scanned level's walkable floor out to the collider's faces, and its zones and boundary walls with it."""

from __future__ import annotations

from collections.abc import Sequence

import attrs
import numpy as np
import shapely
import shapely.ops
from numpy.typing import NDArray
from scipy import ndimage
from shapely.geometry.base import BaseGeometry

from arena_assets.impl.scan_floor.mesh import WorldMesh, sample_surface
from arena_assets.impl.scan_floor.options import FloorOptions
from arena_assets.impl.scan_floor.raster import Grid, components, distance, even_odd
from arena_assets.impl.scan_floor.surface import LevelSurface, measure
from arena_assets.impl.splat_segment.walls import Point2D, WallChain2D

BOUNDARY = "scan_boundary"
"""The wall kind that outlines a scan's walkable floor."""

_FOUR = ndimage.generate_binary_structure(2, 1)
_EIGHT = ndimage.generate_binary_structure(2, 2)
_OVERLAP = 2
"""Cells by which a grown outline reaches back over the floor it grows from."""
_NOTCH = 0.04
"""Gaps narrower than this between a grown outline and the outline it grew from are closed (m)."""


@attrs.frozen
class FloorGrowth:
    """A level's floor before and after growing, with its zones and walls."""

    zones: tuple[tuple[Point2D, ...], ...]
    """In input order; a zone that did not grow is returned as given."""
    walls: tuple[WallChain2D, ...]
    """The level's walls: closed boundary loops that changed re-traced on the new outline, every other wall as given."""
    floor_before: BaseGeometry
    floor_after: BaseGeometry
    zone_added_m2: tuple[float, ...]
    posts_closed: int
    surface: LevelSurface

    @property
    def added_m2(self) -> float:
        return float(self.floor_after.area - self.floor_before.area)

    def changed_walls(self, before: Sequence[WallChain2D]) -> tuple[tuple[WallChain2D, ...], tuple[WallChain2D, ...]]:
        """The walls dropped from ``before`` and the walls added."""
        old, new = set(before), set(self.walls)
        return tuple(w for w in before if w not in new), tuple(w for w in self.walls if w not in old)


def outline_floor(walls: Sequence[WallChain2D]) -> BaseGeometry:
    """The floor the closed boundary loops outline: inside an odd number of them (a loop round a pillar cuts it out)."""
    return even_odd([shapely.make_valid(shapely.Polygon(w.path)) for w in walls if w.kind == BOUNDARY and w.closed and len(w.path) >= 3])


def grow_to_faces(
    zones: Sequence[Sequence[Point2D]],
    walls: Sequence[WallChain2D],
    collider: WorldMesh,
    *,
    flights: Sequence[Sequence[Point2D]] = (),
    carved: BaseGeometry | None = None,
    only_within: BaseGeometry | None = None,
    options: FloorOptions | None = None,
) -> FloorGrowth:
    """Grow the floor the closed ``scan_boundary`` loops outline by ``options.grow``, and up to ``options.reach`` where
    the collider shows a face within reach, so it ends at that face; then the zones over the new floor beside them.

    Growth only crosses cells that are walkable: the collider has floor there at the local height (or the rounded foot
    of a face), nothing at walking height, no step edge, no steep slope. It never crosses another wall (open walls,
    other kinds) or a stair or escalator footprint (``flights``). Gaps under ``options.post_area`` that it closes round
    become floor.

    ``carved`` are the footprints of objects carved out of the scan into their own models: the collider is ignored
    there and a footprint within ``options.reach`` of the floor joins it whole, the floor then growing on from it to
    the face behind. ``only_within`` limits all growth to that area.
    """
    options = options or FloorOptions()
    shell = [w for w in walls if w.kind == BOUNDARY and w.closed and len(w.path) >= 3]
    other = [w for w in walls if w not in shell]
    floor0 = outline_floor(shell) if shell else shapely.union_all([shapely.make_valid(shapely.Polygon(z)) for z in zones if len(z) >= 3])
    carved_geom = shapely.make_valid(carved) if carved is not None else shapely.Polygon()

    bounds_geom = shapely.union_all([floor0, carved_geom])
    if bounds_geom.is_empty:
        raise ValueError("the level has neither boundary loops nor zones")
    grid = Grid.covering(bounds_geom.bounds, options.resolution, options.band + 4 * options.resolution)
    allowed = grid.fill(only_within) if only_within is not None else np.ones(grid.shape, dtype=bool)
    f0 = grid.fill(floor0)
    carved_cells = grid.fill(carved_geom) & allowed & ~f0 if not carved_geom.is_empty else np.zeros(grid.shape, dtype=bool)
    joined = _joined_footprints(f0, carved_cells, options)
    seeds = f0 | joined

    region = (grid.x0, grid.y0, grid.x0 + grid.width * grid.res, grid.y0 + grid.height * grid.res)
    samples = sample_surface(collider, 0.7 * options.resolution, options.min_up_cos, region)
    surface = measure(samples, grid, seeds, carved_cells, options)

    barrier = grid.stroke([w.path + ((w.path[0],) if w.closed else ()) for w in other])
    for flight in flights:
        if len(flight) >= 3:
            barrier |= grid.fill(shapely.Polygon(flight))
    walk = surface.walkable & ~barrier & allowed

    reach_cells, grow_cells = options.cells(options.reach), options.cells(options.grow)
    from_floor = distance(~seeds)
    to_face = distance(~surface.blocked)
    along = _walk_within(seeds, walk, reach_cells)
    cand = along & ~seeds & ((from_floor <= grow_cells) | ((from_floor <= reach_cells) & (from_floor + to_face <= reach_cells + 1.0)))
    labels, _ = components(cand | seeds, _FOUR)
    keep = np.unique(labels[seeds])
    grown = np.isin(labels, keep[keep > 0]) & ~f0

    posts = _closed_gaps(f0, f0 | grown, options) & allowed
    new_cells = grown | posts

    floor1 = _without_new_gaps(_join(floor0, _outline(grid, new_cells, f0, options)), floor0, options.post_area) if new_cells.any() else floor0

    new_walls = _retrace(shell, floor0, floor1) + other
    inner = grid.fill(carved_geom) & allowed & f0 if not carved_geom.is_empty else np.zeros(grid.shape, dtype=bool)
    new_zones, zone_added = _grow_zones(zones, grid, new_cells, joined, inner, floor1, options)
    return FloorGrowth(
        zones=new_zones,
        walls=tuple(new_walls),
        floor_before=floor0,
        floor_after=floor1,
        zone_added_m2=zone_added,
        posts_closed=components(posts, _FOUR)[1],
        surface=surface,
    )


def _walk_within(seeds: NDArray[np.bool_], walk: NDArray[np.bool_], cells: float) -> NDArray[np.bool_]:
    """``walk`` cells within ``cells`` of ``seeds`` along ``walk`` (octagonal steps), so growth that has come round the
    end of a thin wall does not spread on behind it."""
    out = seeds.copy()
    for i in range(int(np.ceil(cells))):
        out |= np.asarray(ndimage.binary_dilation(out, structure=_FOUR if i % 2 == 0 else _EIGHT), dtype=bool) & walk
    return out


def _joined_footprints(f0: NDArray[np.bool_], carved: NDArray[np.bool_], options: FloorOptions) -> NDArray[np.bool_]:
    """Carved footprints (connected parts) within ``options.reach`` of the floor."""
    if not carved.any():
        return carved
    near = distance(~f0) <= options.cells(options.reach)
    labels, _ = components(carved, _FOUR)
    keep = np.unique(labels[carved & near])
    return np.isin(labels, keep[keep > 0])


def _closed_gaps(f0: NDArray[np.bool_], f1: NDArray[np.bool_], options: FloorOptions) -> NDArray[np.bool_]:
    """Gaps in ``f1`` under ``options.post_area`` that ``f0`` did not enclose already (posts the growth closed round)."""
    outside0, _ = components(~f0, _FOUR)
    border0 = np.unique(np.concatenate([outside0[0], outside0[-1], outside0[:, 0], outside0[:, -1]]))
    open0 = np.isin(outside0, border0[border0 > 0])
    gaps, n = components(~f1, _FOUR)
    if n == 0:
        return np.zeros(f0.shape, dtype=bool)
    border = np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]]))
    size = ndimage.sum_labels(np.ones(f0.shape), gaps, index=np.arange(n + 1))
    was_open = ndimage.maximum(open0, gaps, index=np.arange(n + 1)) > 0
    small = (size * options.resolution**2 < options.post_area) & was_open
    small[border] = False
    small[0] = False
    return small[gaps]


def _outline(grid: Grid, cells: NDArray[np.bool_], under: NDArray[np.bool_], options: FloorOptions) -> BaseGeometry:
    """``cells`` as simplified polygons that reach ``_OVERLAP`` cells into the neighbouring ``under`` cells.

    Cell edges and the old outline do not line up; the overlap leaves no sliver between them, also after simplifying.
    """
    reach = np.asarray(ndimage.binary_dilation(cells, structure=_FOUR, iterations=_OVERLAP), dtype=bool) & under
    return shapely.simplify(grid.polygons(cells | reach), options.simplify, preserve_topology=True)


def _join(base: BaseGeometry, added: BaseGeometry) -> BaseGeometry:
    """``base`` and ``added`` as one valid geometry on a 1 mm grid, notches under ``_NOTCH`` wide closed where they meet
    (a vertex of ``base`` just past the simplified outline); away from ``added``, ``base`` keeps its vertices."""
    union = shapely.union(base, added)
    closed = shapely.buffer(shapely.buffer(union, _NOTCH / 2, join_style="mitre"), -_NOTCH / 2, join_style="mitre")
    near = shapely.buffer(added, _NOTCH, join_style="mitre")
    return shapely.set_precision(shapely.make_valid(shapely.union(union, shapely.intersection(closed, near))), 1e-3)


def _without_new_gaps(floor: BaseGeometry, before: BaseGeometry, max_area: float) -> BaseGeometry:
    """``floor`` without the holes and new islands under ``max_area`` that ``before`` did not have: slivers left by
    simplifying, and the bits of a pillar's old outline the floor grew round (the pillar is smaller than that)."""
    old_holes = [shapely.Polygon(r) for poly in shapely.get_parts(before) if isinstance(poly, shapely.Polygon) for r in poly.interiors]

    def kept(ring: shapely.LinearRing) -> bool:
        hole = shapely.Polygon(ring)
        return hole.area >= max_area or any(abs(h.area - hole.area) < 1e-6 and shapely.symmetric_difference(h, hole).area < 1e-6 for h in old_holes)

    parts = [shapely.Polygon(p.exterior, [r for r in p.interiors if kept(r)]) for p in shapely.get_parts(floor) if isinstance(p, shapely.Polygon)]
    return shapely.union_all([p for p in parts if p.area >= max_area or p.intersects(before)])


def _ring_points(ring: shapely.LinearRing) -> tuple[Point2D, ...]:
    return tuple((float(x), float(y)) for x, y in list(ring.coords)[:-1])


def _rings(floor: BaseGeometry) -> list[shapely.LinearRing]:
    return [ring for poly in shapely.get_parts(floor) if isinstance(poly, shapely.Polygon) for ring in (poly.exterior, *poly.interiors)]


def _retrace(shell: Sequence[WallChain2D], floor0: BaseGeometry, floor1: BaseGeometry) -> list[WallChain2D]:
    """Closed boundary loops on ``floor1``'s outline: an old loop the outline still follows exactly stays as it was."""
    if shapely.equals_exact(floor0, floor1, tolerance=0.0) or floor0.equals(floor1):
        return list(shell)
    old = {i: shapely.Polygon(w.path) for i, w in enumerate(shell)}
    out: list[WallChain2D] = []
    used: set[int] = set()
    for ring in _rings(floor1):
        poly = shapely.Polygon(ring)
        match = next((i for i, p in old.items() if i not in used and abs(p.area - poly.area) < 1e-6 and shapely.symmetric_difference(p, poly).area < 1e-6), None)
        if match is not None:
            used.add(match)
            out.append(shell[match])
            continue
        path = _ring_points(ring)
        if len(path) >= 3:
            out.append(WallChain2D(path=path, closed=True, kind=BOUNDARY))
    return out


def _grow_zones(
    zones: Sequence[Sequence[Point2D]],
    grid: Grid,
    new_cells: NDArray[np.bool_],
    joined: NDArray[np.bool_],
    inner: NDArray[np.bool_],
    floor1: BaseGeometry,
    options: FloorOptions,
) -> tuple[tuple[tuple[Point2D, ...], ...], tuple[float, ...]]:
    """Each zone over the new floor cells it reaches first (4-connected) within ``options.reach`` of the zones or of a
    joined carved footprint, so no zone runs along new floor beside floor that was in no zone; polygons as before.

    A carved footprint on floor in no zone (``inner``) that comes within ``options.reach`` of a zone joins it whole, as
    a footprint joins the floor. A zone never closes round what is not its own: growth that would leave a hole is
    split across it and only the parts that leave none are kept (a world.yaml zone is a ring)."""
    polys = [shapely.make_valid(shapely.Polygon(z)) if len(z) >= 3 else shapely.Polygon() for z in zones]
    label = np.zeros(grid.shape, dtype=np.int32)
    for i, poly in enumerate(polys):
        if not poly.is_empty:
            label[grid.fill(poly) & (label == 0)] = i + 1
    reach = options.cells(options.reach) + 2.0
    footprints, _ = components((joined | inner) & (label == 0), _FOUR)
    near_zone = distance(label == 0) <= reach
    whole = np.isin(footprints, np.setdiff1d(np.unique(footprints[near_zone]), [0]))
    near = distance(~((label > 0) | joined | whole)) <= reach
    free = ((new_cells & near) | whole) & (label == 0)
    while True:
        changed = False
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            neighbour = np.roll(label, step, axis=axis)
            edge = [slice(None), slice(None)]
            edge[axis] = slice(0, 1) if step == 1 else slice(-1, None)
            neighbour[tuple(edge)] = 0
            take = free & (label == 0) & (neighbour > 0)
            if take.any():
                label[take] = neighbour[take]
                changed = True
        if not changed:
            break

    taken = shapely.union_all([p for p in polys if not p.is_empty])
    out: list[tuple[Point2D, ...]] = []
    added: list[float] = []
    for i, (zone, poly) in enumerate(zip(zones, polys, strict=True)):
        cells = free & (label == i + 1)
        piece: BaseGeometry = shapely.Polygon()
        if cells.any() and not poly.is_empty:
            part = shapely.intersection(_outline(grid, cells, label == i + 1, options), floor1)
            grown = shapely.difference(_join(poly, part), shapely.difference(taken, poly))
            pieces = [g for g in shapely.get_parts(shapely.set_precision(shapely.make_valid(grown), 1e-3)) if isinstance(g, shapely.Polygon)]
            if pieces:
                main = max(pieces, key=lambda g: g.intersection(poly).area)
                piece = _ring_with(poly, shapely.difference(main, poly), options)
        if not isinstance(piece, shapely.Polygon) or piece.is_empty or piece.area <= poly.area + 1e-6:
            out.append(tuple((float(x), float(y)) for x, y in zone))
            added.append(0.0)
            continue
        out.append(_ring_points(piece.exterior))
        added.append(float(piece.area - poly.area))
        taken = shapely.union(taken, piece)
    return tuple(out), tuple(added)


def _ring_with(base: BaseGeometry, extra: BaseGeometry, options: FloorOptions) -> BaseGeometry:
    """``base`` (a ring) with what of ``extra`` leaves it a ring. A part that would close round a hole is split where
    it meets the hole, along x and y, and the pieces tried in turn; a piece under a cell that still closes it goes.
    Holes under ``options.post_area`` are posts the floor took in, and filled; a part that reaches ``base`` only
    through another waits for it."""
    cell_area = options.resolution**2
    out = base
    todo = sorted(shapely.get_parts(extra), key=lambda p: -p.area)
    waiting: list[BaseGeometry] = []
    while todo:
        part = todo.pop(0)
        joined = _join(out, part)
        if not isinstance(joined, shapely.Polygon):
            waiting.append(part)
            continue
        holes = [shapely.Polygon(h) for h in joined.interiors if shapely.Polygon(h).area >= options.post_area]
        if not holes:
            out = shapely.Polygon(joined.exterior)
            todo = sorted(todo + waiting, key=lambda p: -p.area)
            waiting = []
            continue
        if part.area < cell_area:
            continue
        contact = shapely.intersection(part, holes[0].buffer(options.resolution + _NOTCH))
        x, y = (part if contact.is_empty else contact).representative_point().coords[0]
        x0, y0, x1, y1 = part.bounds
        halves = shapely.get_parts(shapely.ops.split(part, shapely.LineString([(x, y0 - 1.0), (x, y1 + 1.0)])))
        pieces = [q for h in halves for q in shapely.get_parts(shapely.ops.split(h, shapely.LineString([(x0 - 1.0, y), (x1 + 1.0, y)])))]
        if len(pieces) > 1:
            todo = sorted(todo + pieces, key=lambda p: -p.area)
    return out
