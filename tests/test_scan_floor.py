"""Growing a scanned level's floor to its collider's faces, on a synthetic room."""

from __future__ import annotations

import numpy as np
import pytest
import shapely

pytest.importorskip("cv2")
pytest.importorskip("scipy")
pytest.importorskip("skimage")

from arena_assets.impl.scan_floor import BOUNDARY, FloorOptions, Grid, WorldMesh, grow_to_faces, outline_floor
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


def test_other_walls_and_flights_stop_growth() -> None:
    floor, pillar = _scan_outline()
    glass = WallChain2D(path=((0.0, 0.1), (4.0, 0.1)), closed=False, kind=BOUNDARY)
    stairs = [((0.0, 1.0), (0.1, 1.0), (0.1, 2.0), (0.0, 2.0))]
    growth = grow_to_faces(_zones(floor), [_loop(floor), _loop(pillar), glass], _room(), flights=stairs)
    assert growth.floor_after.bounds[1] > 0.1
    assert not growth.floor_after.contains(shapely.Point(0.05, 1.5))
    assert glass in growth.walls
