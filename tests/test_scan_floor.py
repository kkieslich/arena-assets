"""Growing a scanned level's floor to its collider's faces, on a synthetic room."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import shapely
from shapely.geometry.base import BaseGeometry

pytest.importorskip("cv2")
pytest.importorskip("scipy")
pytest.importorskip("skimage")

from arena_assets.impl.scan_floor import BOUNDARY, Flight, FloorOptions, Grid, WorldMesh, cut_flights, find_flights, grow, grow_to_faces, outline_floor
from arena_assets.impl.splat_segment.walls import WallChain2D

# A 4 x 3 m room: walls 2 m high on x = 0 and 4, y = 0 and 3, a 0.5 m pillar at (2, 1.5), a 0.2 m platform over
# x 3-4, y 0-1 and a cabinet against the north wall over x 0.7-1.3, y 2.6-3.
PILLAR = (1.75, 1.25, 2.25, 1.75)
PLATFORM = (3.0, 0.0, 4.0, 1.0, 0.2)
CABINET = (0.7, 2.6, 1.3, 3.0)


def _box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], dtype=np.float64)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    f = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], dtype=np.int64)
    return v, f


def _room() -> WorldMesh:
    parts = [
        _box(-0.5, -0.5, -0.1, 4.5, 3.5, 0.0),
        _box(-0.1, 0.0, 0.0, 0.0, 3.0, 2.0),
        _box(4.0, 0.0, 0.0, 4.1, 3.0, 2.0),
        _box(0.0, -0.1, 0.0, 4.0, 0.0, 2.0),
        _box(0.0, 3.0, 0.0, 4.0, 3.1, 2.0),
        _box(PILLAR[0], PILLAR[1], 0.0, PILLAR[2], PILLAR[3], 2.0),
        _box(PLATFORM[0], PLATFORM[1], 0.0, PLATFORM[2], PLATFORM[3], PLATFORM[4]),
        _box(CABINET[0], CABINET[1], 0.0, CABINET[2], CABINET[3], 0.9),
    ]
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    return WorldMesh(vertices=np.concatenate([v for v, _ in parts]), faces=np.concatenate([f + o for (_, f), o in zip(parts, offsets, strict=True)]))


def _loop(poly: shapely.Polygon) -> WallChain2D:
    return WallChain2D(path=tuple((float(x), float(y)) for x, y in list(poly.exterior.coords)[:-1]), closed=True, kind=BOUNDARY)


def _scan_outline() -> tuple[shapely.Polygon, shapely.Polygon]:
    """The floor as a scan pipeline that keeps 0.15 m off every face draws it, and the pillar's loop."""
    room = shapely.box(0.0, 0.0, 4.0, 3.0)
    blocked = shapely.union_all([shapely.box(*PLATFORM[:4]), shapely.box(*CABINET)])
    floor = shapely.difference(room, blocked).buffer(-0.15, join_style="mitre")
    pillar = shapely.box(*PILLAR).buffer(0.15, join_style="mitre")
    return floor, pillar


def _zones(floor: shapely.Polygon) -> list[list[tuple[float, float]]]:
    halves = [shapely.intersection(floor, shapely.box(-1, -1, 2.0, 4)), shapely.intersection(floor, shapely.box(2.0, -1, 5, 4))]
    return [[(float(x), float(y)) for x, y in list(h.exterior.coords)[:-1]] for h in halves]


def test_polygons_keep_a_ring_one_cell_wide() -> None:
    grid = Grid(x0=0.0, y0=0.0, res=0.1, width=8, height=7)
    mask = np.zeros(grid.shape, dtype=bool)
    mask[1:6, 1:7] = True
    mask[2:5, 2:6] = False
    geom = grid.polygons(mask)
    assert geom.area == pytest.approx(mask.sum() * 0.01, abs=0.01)
    assert len(shapely.get_parts(geom)[0].interiors) == 1


def test_outline_floor_cuts_out_pillar_loops() -> None:
    floor, pillar = _scan_outline()
    out = outline_floor([_loop(floor), _loop(pillar)])
    assert out.area == pytest.approx(floor.area - pillar.area)


def test_floor_grows_to_the_faces() -> None:
    floor, pillar = _scan_outline()
    walls = [_loop(floor), _loop(pillar)]
    growth = grow_to_faces(_zones(floor), walls, _room())
    after = growth.floor_after
    x0, y0, x1, y1 = after.bounds
    assert x0 == pytest.approx(0.0, abs=0.04)
    assert y0 == pytest.approx(0.0, abs=0.04)
    assert x1 == pytest.approx(4.0, abs=0.04)
    assert y1 == pytest.approx(3.0, abs=0.04)
    hole = shapely.Polygon(max((r for p in shapely.get_parts(after) for r in p.interiors), key=lambda r: shapely.Polygon(r).area))
    assert hole.area == pytest.approx(0.25, abs=0.05)
    # Not onto the platform (a step edge), not into the cabinet (a face), nothing outside the room.
    assert not after.contains(shapely.Point(3.5, 0.5))
    assert not after.contains(shapely.Point(1.0, 2.8))
    assert shapely.difference(after, shapely.box(-0.04, -0.04, 4.04, 3.04)).area < 1e-3
    # Both zones grew, they do not overlap, and the walls are the new outline's loops.
    zones = [shapely.Polygon(z) for z in growth.zones]
    assert all(a > 0.1 for a in growth.zone_added_m2)
    assert zones[0].intersection(zones[1]).area < 1e-4
    assert shapely.symmetric_difference(outline_floor(growth.walls), after).area < 1e-3
    assert all(shapely.Polygon(w.path).is_valid for w in growth.walls)


def test_growth_stops_at_the_reach_where_no_face_is_near() -> None:
    floor = shapely.box(1.0, 1.0, 2.0, 2.0)
    open_floor = WorldMesh(*_box(-1.0, -1.0, -0.1, 4.0, 4.0, 0.0))
    growth = grow_to_faces([], [_loop(floor)], open_floor)
    assert growth.floor_after.bounds[0] == pytest.approx(1.0 - FloorOptions().grow, abs=0.03)


def test_carved_footprint_joins_and_floor_runs_to_the_wall_behind() -> None:
    floor, pillar = _scan_outline()
    walls = [_loop(floor), _loop(pillar)]
    footprint = shapely.box(*CABINET)
    growth = grow_to_faces(_zones(floor), walls, _room(), carved=footprint, only_within=footprint.buffer(0.35))
    after = growth.floor_after
    assert after.contains(shapely.Point(1.0, 2.9))
    # Only next to the footprint did anything change.
    assert shapely.difference(after, growth.floor_before).difference(footprint.buffer(0.35 + FloorOptions().simplify)).area < 1e-3
    assert growth.zone_added_m2[0] > 0.2


def _hall(*posts: tuple[float, float, float, float]) -> WorldMesh:
    """A 4 x 3 m room with 2 m walls and 2 m posts."""
    parts = [
        _box(-0.5, -0.5, -0.1, 4.5, 3.5, 0.0),
        _box(-0.1, 0.0, 0.0, 0.0, 3.0, 2.0),
        _box(4.0, 0.0, 0.0, 4.1, 3.0, 2.0),
        _box(0.0, -0.1, 0.0, 4.0, 0.0, 2.0),
        _box(0.0, 3.0, 0.0, 4.0, 3.1, 2.0),
        *(_box(x0, y0, 0.0, x1, y1, 2.0) for x0, y0, x1, y1 in posts),
    ]
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    return WorldMesh(vertices=np.concatenate([v for v, _ in parts]), faces=np.concatenate([f + o for (_, f), o in zip(parts, offsets, strict=True)]))


def _ring(poly: BaseGeometry) -> list[tuple[float, float]]:
    assert isinstance(poly, shapely.Polygon) and not poly.interiors
    return [(float(x), float(y)) for x, y in list(poly.exterior.coords)[:-1]]


def test_a_zone_never_closes_round_a_post() -> None:
    # The zone wraps the post's loop but for a slit; growing round the post would close it round the post.
    post = (1.85, 1.35, 2.15, 1.65)
    inner = shapely.box(0.0, 0.0, 4.0, 3.0).buffer(-0.15, join_style="mitre")
    loop = shapely.box(*post).buffer(0.15, join_style="mitre")
    zone = shapely.difference(inner, shapely.union(loop, shapely.box(1.95, 1.7, 2.05, 3.0)))
    growth = grow_to_faces([_ring(zone)], [_loop(inner), _loop(loop)], _hall(post))
    grown = shapely.Polygon(growth.zones[0])
    assert growth.zone_added_m2[0] > 0.5
    assert grown.is_valid and grown.intersection(shapely.box(*post)).area < 0.01  # the post is 0.09 m²


@pytest.mark.parametrize("footprint", [(0.8, 1.5, 1.6, 2.5), (0.9, 1.5, 1.1, 1.7)], ids=["table", "plant"])
def test_a_footprint_on_floor_in_no_zone_joins_the_zone_it_reaches(footprint: tuple[float, float, float, float]) -> None:
    inner = shapely.box(0.0, 0.0, 4.0, 3.0).buffer(-0.15, join_style="mitre")
    zone = shapely.difference(inner, shapely.box(1.0, 1.0, 2.0, 3.0))
    carved = shapely.box(*footprint)
    growth = grow_to_faces([_ring(zone)], [_loop(inner)], _hall(), carved=carved, only_within=carved.buffer(0.35))
    assert shapely.Polygon(growth.zones[0]).intersection(carved).area == pytest.approx(carved.area, abs=0.005)


def test_a_zone_keeps_what_of_a_part_closing_round_a_hole_leaves_it_a_ring() -> None:
    # The part closes the notch from one side: a cut through the middle of the notch would miss it.
    zone = shapely.difference(shapely.box(0.0, 0.0, 3.0, 3.0), shapely.box(1.0, 1.0, 3.0, 2.0))
    part = shapely.box(3.0, 0.0, 3.3, 3.0)
    grown = grow._ring_with(zone, part, FloorOptions())
    assert isinstance(grown, shapely.Polygon) and not grown.interiors
    assert grown.intersection(shapely.box(1.0, 1.0, 3.0, 2.0)).area < 1e-6
    assert grown.intersection(part).area > 0.8 * part.area


def test_other_walls_and_flights_stop_growth() -> None:
    floor, pillar = _scan_outline()
    glass = WallChain2D(path=((0.0, 0.1), (4.0, 0.1)), closed=False, kind=BOUNDARY)
    stairs = [((0.0, 1.0), (0.1, 1.0), (0.1, 2.0), (0.0, 2.0))]
    growth = grow_to_faces(_zones(floor), [_loop(floor), _loop(pillar), glass], _room(), flights=stairs)
    assert growth.floor_after.bounds[1] > 0.1
    assert not growth.floor_after.contains(shapely.Point(0.05, 1.5))
    assert glass in growth.walls


def test_growth_does_not_spread_behind_a_thin_wall_past_its_end() -> None:
    # A 5 cm partition at x = 1 from y = 0 to 2.5 with floor on both sides; the scanned floor is x 1.1-3, y 0.15-2.85.
    floor = shapely.box(1.1, 0.15, 3.0, 2.85)
    mesh = [_box(-0.5, -0.5, -0.1, 3.5, 3.5, 0.0), _box(0.95, 0.0, 0.0, 1.0, 2.5, 2.0)]
    offsets = [0, len(mesh[0][0])]
    hall = WorldMesh(vertices=np.concatenate([v for v, _ in mesh]), faces=np.concatenate([f + o for (_, f), o in zip(mesh, offsets, strict=True)]))
    after = grow_to_faces([], [_loop(floor)], hall).floor_after
    assert after.contains(shapely.Point(1.05, 1.0))
    assert not after.intersects(shapely.box(0.5, 0.4, 0.94, 2.2))


def _corridor() -> tuple[WorldMesh, np.ndarray, shapely.Polygon]:
    """A corridor x 0-6, y 0-1.2 with a 0.15 m platform from x = 3 on and a 0.08 m ledge along its north wall before
    it: the collider and the splat's flat floor points (2 cm apart, 5 mm noise)."""
    parts = [
        _box(-0.5, -0.5, -0.1, 3.0, 1.7, 0.0),
        _box(3.0, -0.5, -0.1, 6.5, 1.7, 0.15),
        _box(0.0, 1.05, 0.0, 3.0, 1.2, 0.08),
        _box(0.0, -0.1, 0.0, 6.0, 0.0, 2.0),
        _box(0.0, 1.2, 0.0, 6.0, 1.3, 2.0),
    ]
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    mesh = WorldMesh(vertices=np.concatenate([v for v, _ in parts]), faces=np.concatenate([f + o for (_, f), o in zip(parts, offsets, strict=True)]))
    rng = np.random.default_rng(3)
    x, y = np.meshgrid(np.arange(0.01, 6.0, 0.02), np.arange(0.01, 1.2, 0.02))
    x, y = x.ravel(), y.ravel()
    z = np.where(x >= 3.0, 0.15, np.where(y >= 1.05, 0.08, 0.0)) + rng.normal(0.0, 0.005, x.size)
    return mesh, np.column_stack([x, y, z]), shapely.box(0.0, 0.0, 6.0, 1.2)


def test_a_step_across_a_corridor_is_a_flight_robots_cannot_take() -> None:
    mesh, points, floor = _corridor()
    flights = find_flights(points, floor, mesh)
    assert len(flights) == 1
    (flight,) = flights
    assert flight.up == "+x"
    assert flight.rise == pytest.approx(0.15, abs=0.02)
    assert flight.base == pytest.approx(0.0, abs=0.02)
    x0, y0, x1, y1 = flight.footprint.bounds
    assert x0 < 3.0 < x1 and x1 - x0 <= 0.4
    assert y0 <= 0.0 and y1 >= 1.2
    assert not flight.is_ramp(FloorOptions())
    entry = flight.entry("step_0_0", "0")
    assert entry["floor"] is False and entry["to"] == "0" and entry["sides"]["left"]["kind"] == BOUNDARY

    zone = [(0.0, 0.0), (6.0, 0.0), (6.0, 1.2), (0.0, 1.2)]
    cut = cut_flights([zone], [_loop(floor)], flights)
    assert [i for i, _ in cut.zones] == [0, 0]
    assert len(shapely.get_parts(cut.floor)) == 2
    assert shapely.symmetric_difference(outline_floor(cut.walls), cut.floor).area < 1e-3


def test_level_floor_and_ledges_make_no_flight() -> None:
    mesh, points, _ = _corridor()
    flat = points[points[:, 0] < 3.0]
    assert find_flights(flat, shapely.box(0.0, 0.0, 3.0, 1.2), mesh) == []


def _corridor_rising(height: Callable[[np.ndarray], np.ndarray]) -> tuple[np.ndarray, shapely.Polygon, WorldMesh]:
    """A corridor x 0-6, y 0-1.2 whose floor is ``height(x)`` high: the splat's flat floor points (2 cm apart, 5 mm
    noise), the floor, and the collider (a 0.1 m height field)."""
    gx, gy = np.meshgrid(np.arange(-0.5, 6.51, 0.1), np.arange(-0.5, 1.71, 0.1))
    vertices = np.column_stack([gx.ravel(), gy.ravel(), height(gx.ravel())])
    nx = gx.shape[1]
    corner = (np.arange(gx.shape[0] - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    faces = np.concatenate([np.column_stack([corner, corner + 1, corner + nx + 1]), np.column_stack([corner, corner + nx + 1, corner + nx])])
    rng = np.random.default_rng(5)
    x, y = np.meshgrid(np.arange(0.01, 6.0, 0.02), np.arange(0.01, 1.2, 0.02))
    x, y = x.ravel(), y.ravel()
    points = np.column_stack([x, y, height(x) + rng.normal(0.0, 0.005, x.size)])
    return points, shapely.box(0.0, 0.0, 6.0, 1.2), WorldMesh(vertices=vertices, faces=faces)


def _slope(x0: float, x1: float, rise: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda x: rise * np.clip((x - x0) / (x1 - x0), 0.0, 1.0)


def test_slopes_are_measured_from_plateau_to_plateau() -> None:
    options = FloorOptions()
    assert all(f.is_ramp(options) for f in find_flights(*_corridor_rising(_slope(2.0, 4.0, 0.12)), options))
    (steep,) = find_flights(*_corridor_rising(_slope(2.5, 3.5, 0.3)), options)
    assert not steep.is_ramp(options) and steep.slope == pytest.approx(0.3, abs=0.06)
    (steps,) = find_flights(*_corridor_rising(lambda x: 0.1 * (x >= 3.0) + 0.12 * (x >= 3.35)), options)
    assert not steps.is_ramp(options) and steps.rise == pytest.approx(0.22, abs=0.03)


@pytest.mark.parametrize(("gap", "rise"), [(0.2, 0.25), (0.3, 0.2), (0.3, 0.15)])
def test_floors_at_two_heights_do_not_grow_together(gap: float, rise: float) -> None:
    # The collider climbs between them over the gap: too steep for floor, yet under a face's height.
    _, _, mesh = _corridor_rising(_slope(3.0 - gap / 2.0, 3.0 + gap / 2.0, rise))
    low, high = shapely.box(0.0, 0.0, 3.0 - gap / 2.0, 1.2), shapely.box(3.0 + gap / 2.0, 0.0, 6.0, 1.2)
    growth = grow_to_faces(_zones(low) + _zones(high), [_loop(low), _loop(high)], mesh)
    assert len(shapely.get_parts(growth.floor_after)) == 2


def test_a_ridge_on_an_even_slope_is_no_step() -> None:
    # 0.07 m apart over a metre, the floors either side of a 5 cm ridge only carry on the slope.
    assert find_flights(*_corridor_rising(lambda x: 0.07 * x + 0.05 * (np.abs(x - 3.0) < 0.05))) == []


def test_floors_either_side_of_a_gap_make_no_step() -> None:
    points, floor, mesh = _corridor_rising(lambda x: 0.2 * (x >= 3.0))
    apart = shapely.difference(floor, shapely.box(2.95, -1.0, 3.05, 2.0))
    assert find_flights(points[np.abs(points[:, 0] - 3.0) > 0.05], apart, mesh) == []


def test_a_flight_inside_a_zone_splits_it() -> None:
    flight = Flight(mouth=(2.0, 1.5), up="+x", length=0.4, width=1.0, base=0.0, rise=0.2, slope=0.5, risers=2)
    zone = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
    cut = cut_flights([zone], [_loop(shapely.Polygon(zone))], [flight])
    pieces = [shapely.Polygon(ring) for _, ring in cut.zones]
    assert len(pieces) == 2 and all(not p.interiors for p in pieces)
    assert sum(p.area for p in pieces) == pytest.approx(12.0 - 0.4, abs=1e-3)
    assert all(p.intersection(flight.footprint).area < 1e-6 for p in pieces)
