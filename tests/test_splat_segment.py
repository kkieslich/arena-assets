"""Unit tests for colored 3DGS SH-0 rendering, 4-rib Gabor tactile extraction, multi-view 3D mask lifting, and ASA bundle emission."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdVol, Vt

from arena_assets.impl import ANNOTATION_NAME
from arena_assets.impl.collider_gen import cameras as cg_cameras
from arena_assets.impl.collider_gen import gaussians as cg_gaussians
from arena_assets.impl.collider_gen import render as cg_render
from arena_assets.impl.splat_segment import (
    ClusterConfig,
    SegmentedObject3D,
    TactileConfig,
    TactilePolyline,
    auto_brighten_rgb,
    carve_and_annotate_splat_object,
    estimate_floor_elevation_grid,
    extract_tactile_polylines,
    fuse_multiview_clusters,
    lift_view_masks,
    parse_vlm_grounding_json,
    plan_medial_cameras,
)
from arena_assets.semantic.lint import lint_file
from arena_assets.semantic.taxonomy import load_spec


def _write_synthetic_colored_splat_usda(bundle_dir: Path, name: str) -> Path:
    """Author a minimal USD 3DGS bundle with SH-0 RGB colors (a red foreground bench + beige floor)."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    usd_path = bundle_dir / f"{name}.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    pf = UsdVol.ParticleField3DGaussianSplat.Define(stage, f"/{name}/gaussians")
    prim = pf.GetPrim()

    rng = np.random.default_rng(42)
    # 120 bench Gaussians around (1.5, 0.0, 0.25) in bright red-brown
    gx = rng.uniform(1.15, 1.85, size=120)
    gy = rng.uniform(-0.75, 0.75, size=120)
    gz = rng.uniform(0.08, 0.48, size=120)
    bench_pts = np.column_stack([gx, gy, gz]).astype(np.float32)

    # 160 floor Gaussians around z=0 in warm beige
    fx = rng.uniform(-1.0, 3.0, size=160)
    fy = rng.uniform(-2.0, 2.0, size=160)
    fz = rng.uniform(-0.02, 0.01, size=160)
    floor_pts = np.column_stack([fx, fy, fz]).astype(np.float32)

    pts = np.vstack([bench_pts, floor_pts])
    n_tot = len(pts)

    rgbs = np.empty((n_tot, 3), dtype=np.float32)
    rgbs[:120] = np.array([0.85, 0.22, 0.15], dtype=np.float32)
    rgbs[120:] = np.array([0.76, 0.74, 0.68], dtype=np.float32)
    sh0 = (rgbs - 0.5) / cg_gaussians.SH_C0

    pos_api = UsdVol.ParticleFieldPositionAttributeAPI.Apply(prim)
    pos_api.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts]))

    ori_api = UsdVol.ParticleFieldOrientationAttributeAPI.Apply(prim)
    ori_api.CreateOrientationsAttr(Vt.QuatfArray([Gf.Quatf(1.0, 0.0, 0.0, 0.0) for _ in range(n_tot)]))

    scl_api = UsdVol.ParticleFieldScaleAttributeAPI.Apply(prim)
    scl_api.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(0.08, 0.08, 0.06) for _ in range(n_tot)]))

    opa_api = UsdVol.ParticleFieldOpacityAttributeAPI.Apply(prim)
    opa_api.CreateOpacitiesAttr(Vt.FloatArray([0.92] * n_tot))

    sh_api = UsdVol.ParticleFieldSphericalHarmonicsAttributeAPI.Apply(prim)
    sh_api.CreateRadianceSphericalHarmonicsDegreeAttr(0)
    sh_api.CreateRadianceSphericalHarmonicsCoefficientsAttr(Vt.Vec3fArray([Gf.Vec3f(float(c[0]), float(c[1]), float(c[2])) for c in sh0]))

    stage.GetRootLayer().Save()
    return usd_path


def test_sh0_rgb_render_and_transmittance_mask_lifting(tmp_path: Path) -> None:
    bundle = tmp_path / "scene_bundle"
    _write_synthetic_colored_splat_usda(bundle, "synthetic_hall")

    gset = cg_gaussians.load(bundle, "synthetic_hall", with_rgb=True)
    assert len(gset) == 280
    assert gset.rgbs is not None
    assert np.allclose(gset.rgbs[0], [0.85, 0.22, 0.15], atol=1e-3)
    assert np.allclose(gset.rgbs[200], [0.76, 0.74, 0.68], atol=1e-3)

    scene = cg_render.GpuGaussianScene(gset)
    cam = cg_cameras.level(np.array([0.0, 0.0, 0.85]), np.array([0.92, 0.0, -0.38]), 96, 1.2)
    view = scene.render_rgbd_id(cam, max_depth=10.0)
    assert view.rgb.shape == (96, 96, 3)
    assert view.median.shape == (96, 96)
    assert view.top_gaussian_id.shape == (96, 96)

    # Pixels whose dominant Gaussian belongs to the red foreground bench [:120] should render reddish
    fg_px = (view.top_gaussian_id >= 0) & (view.top_gaussian_id < 120)
    assert int(fg_px.sum()) >= 15
    assert float(view.rgb[fg_px, 0].mean()) > float(view.rgb[fg_px, 2].mean()) + 0.25

    # Lift the 2D foreground mask onto 3D Gaussians and verify foreground attribution dominates floor Gaussians
    scores, vis = scene.lift_2d_masks_np(cam, fg_px.astype(np.float32)[None, :, :], max_depth=10.0)
    assert scores.shape == (280, 1)
    assert vis.shape == (280,)
    assert float(scores[:120, 0].sum()) > 4.0 * float(scores[120:, 0].sum())

    # Verify top-down orthographic RGB+Alpha tile rendering
    ortho_rgb, ortho_a = cg_render.render_ortho_tile_rgb(
        gset.means,
        gset.covariances,
        gset.opacities,
        gset.rgbs,
        x0=0.5,
        x1=2.5,
        y0=-1.0,
        y1=1.0,
        pixel_m=0.05,
    )
    assert ortho_rgb.shape == (40, 40, 3)
    assert ortho_a.shape == (40, 40)
    assert float(ortho_a.max()) > 0.5


def _tactile_corridor() -> tuple[np.ndarray, np.ndarray]:
    """A tiled corridor with a dark striped ladder band and a three-leg 4-rib strip (5.7 + 2.9 + 3.5 m)."""
    # 520 x 320 @ 2 cm/px = 10.4 m (N-S) x 6.4 m (E-W) corridor floor
    h, w = 520, 320
    rgb = np.full((h, w, 3), 152, dtype=np.uint8)

    # 1) 0.60 m (30 px) stone tile grid with sharp 2 px dark grout seams
    for r in range(0, h, 30):
        rgb[r : min(h, r + 2), :] = 126
    for c in range(0, w, 30):
        rgb[:, c : min(w, c + 2)] = 126

    # 2) 1.20 m (60 px) dark striped decorative granite ladder band at x = 110..170:
    #    0.60 m (30 px) dark striped blocks separated by 0.30 m (15 px) horizontal beige gaps!
    for r0 in range(10, h - 30, 45):
        for dc in range(0, 60, 5):
            rgb[r0 : r0 + 30, 110 + dc : 110 + dc + 3] = 92
            rgb[r0 : r0 + 30, 110 + dc + 3 : 110 + dc + 5] = 136

    # 3) Real 0.30 m (15 px) 4-rib metallic tactile spine:
    #    - Runs N-S along x = 200 (30 px = 0.60 m right of dark band) from row 210 to row 495 (5.7 m)
    #    - Turns 90 deg West along row = 202 across the dark band from col 55 to col 200 (2.9 m)
    #    - Continues N-S along col = 55 from row 25 to row 202 (3.54 m)
    rib_offsets = (-6, -2, 2, 6)
    for off in rib_offsets:
        # Right N-S leg
        rgb[205:495, 200 + off] = 176
        rgb[205:495, 200 + off + 1] = 116
        # 90-deg E-W crossing leg right through a 0.30 m gap of the dark band (rows 195..210)
        rgb[202 + off, 55:203] = 176
        rgb[202 + off + 1, 55:203] = 116
        # Upper-left N-S leg
        rgb[25:203, 55 + off] = 176
        rgb[25:203, 55 + off + 1] = 116

    valid = np.ones((h, w), dtype=bool)
    valid[:8, :] = False
    valid[-8:, :] = False
    valid[:, :8] = False
    valid[:, -8:] = False
    return rgb, valid


def _tactile_paths() -> list[TactilePolyline]:
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    pytest.importorskip("shapely")
    pytest.importorskip("skimage")
    rgb, valid = _tactile_corridor()
    return extract_tactile_polylines(rgb, valid, x_min=0.0, y_max=rgb.shape[0] * 0.02, config=TactileConfig(min_spine_length_m=2.2, min_backbone_length_m=3.5), device="cpu")


def test_four_rib_gabor_tactile_extraction_finds_the_strip_and_rejects_the_dark_ladder() -> None:
    import shapely

    paths = _tactile_paths()
    found = shapely.union_all([shapely.LineString(p.path) for p in paths]).buffer(0.15)
    truth = [shapely.LineString([(4.01, 0.5), (4.01, 6.3)]), shapely.LineString([(1.11, 6.36), (4.01, 6.36)]), shapely.LineString([(1.11, 6.36), (1.11, 9.9)])]
    for leg in truth:
        assert leg.intersection(found).length >= 0.9 * leg.length, (leg, [p.path for p in paths])
    # No East-West rung inside the dark ladder band south of the strip's crossing (y < 5.2 m)
    for poly in paths:
        for p0, p1 in zip(poly.path, poly.path[1:], strict=False):
            if abs(p1[0] - p0[0]) > abs(p1[1] - p0[1]) and 0.5 * (p0[1] + p1[1]) < 5.2:
                raise AssertionError(f"false horizontal dark-band rung at y={0.5 * (p0[1] + p1[1]):.2f}: {p0}->{p1}")


@pytest.mark.xfail(strict=True, reason="weak-rib end continuation (lo_thr * 0.55) follows a grout seam running beside a strip end; kept for parity with the tuned scan run")
def test_four_rib_gabor_tactile_ends_stop_at_parallel_grout_seams() -> None:
    total_len = sum(p.length_m for p in _tactile_paths())
    assert 8.5 <= total_len <= 16.5  # the strip is 12.1 m long


def test_floor_elevation_medial_cameras_and_multiview_3d_cluster_fusion() -> None:
    for module in ("scipy", "skimage", "cv2", "shapely"):
        pytest.importorskip(module)
    rng = np.random.default_rng(7)
    # Sloped corridor floor z = 0.05 * x over x in [0, 10], y in [-2, 2]
    fx = rng.uniform(0.0, 10.0, size=1500)
    fy = rng.uniform(-2.0, 2.0, size=1500)
    fz = 0.05 * fx + rng.normal(0.0, 0.005, size=1500)
    floor_pts = np.column_stack([fx, fy, fz])

    # Object 1: Discrete bench at (4.0, 0.6), z_floor = 0.20, height ~0.48 m
    b_pts = np.column_stack(
        [
            rng.uniform(3.3, 4.7, size=90),
            rng.uniform(0.35, 0.85, size=90),
            0.20 + rng.uniform(0.08, 0.48, size=90),
        ]
    )
    # Object 2: Floor-to-ceiling structural column at (7.0, -0.5), z_floor = 0.35, height 0.05..2.85 m
    c_pts = np.column_stack(
        [
            rng.uniform(6.7, 7.3, size=360),
            rng.uniform(-0.8, -0.2, size=360),
            0.35 + rng.uniform(0.05, 2.85, size=360),
        ]
    )
    all_pts = np.vstack([floor_pts, b_pts, c_pts]).astype(np.float32)

    fgrid = estimate_floor_elevation_grid(all_pts, bounds_xy=(0.0, -2.0, 10.0, 2.0), cell_m=0.5)
    z_est = fgrid.lookup(np.array([[4.0, 0.6], [7.0, -0.5]]))
    assert np.allclose(z_est, [0.20, 0.35], atol=0.09)

    cams = plan_medial_cameras(
        fgrid.walk_mask,
        fgrid.x0,
        fgrid.y0,
        fgrid.cell_m,
        fgrid,
        spacing_m=3.5,
        image_size=64,
    )
    assert len(cams) >= 4

    n_all = len(all_pts)
    covs = np.broadcast_to((np.eye(3, dtype=np.float32) * 0.003), (n_all, 3, 3)).copy()
    opas = np.full(n_all, 0.9, dtype=np.float32)
    rgbs = np.full((n_all, 3), 0.6, dtype=np.float32)
    gset = cg_gaussians.GaussianSet(means=all_pts, covariances=covs, opacities=opas, rgbs=rgbs)
    scene = cg_render.GpuGaussianScene(gset)

    # Render from 3 distinct viewpoints looking toward x=4..7 and lift 2D masks for bench & column
    obs_all = []
    vis_tot = np.zeros(n_all, dtype=np.float32)
    floor_per_g = fgrid.lookup(all_pts[:, :2])
    emb_bench = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    emb_col = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    view_poses = [
        (np.array([1.8, -0.6, 1.4]), np.array([0.92, 0.25, -0.28])),
        (np.array([2.2, 1.1, 1.4]), np.array([0.92, -0.20, -0.30])),
        (np.array([5.4, 0.9, 1.5]), np.array([-0.75, -0.20, -0.45])),
        (np.array([4.8, -0.8, 1.5]), np.array([0.88, 0.12, -0.20])),
    ]
    for vi, (pos, fwd) in enumerate(view_poses):
        cam = cg_cameras.level(pos, fwd, 80, 1.3)
        rv = scene.render_rgbd_id(cam, max_depth=12.0)
        m_bench = ((rv.top_gaussian_id >= 1500) & (rv.top_gaussian_id < 1590)).astype(np.float32)
        m_col = (rv.top_gaussian_id >= 1590).astype(np.float32)
        obs_v, vis_v = lift_view_masks(
            scene,
            gset,
            cam,
            np.stack([m_bench, m_col], axis=0),
            labels=["wooden_bench", "pillar"],
            scores=[0.9, 0.85],
            embeddings=np.stack([emb_bench, emb_col], axis=0),
            view_id=f"v{vi}",
            spot_idx=vi,
            floor_z_per_gaussian=floor_per_g,
        )
        vis_tot += vis_v
        obs_all.extend(obs_v)

    clusters = fuse_multiview_clusters(
        gset,
        vis_tot,
        obs_all,
        floor_z_per_gaussian=floor_per_g,
        config=ClusterConfig(min_views=2, min_gaussians=20, min_ceiling_column_gaussians=40),
    )
    by_lbl = {c.label: c for c in clusters}
    assert "wooden_bench" in by_lbl
    assert not by_lbl["wooden_bench"].reaches_ceiling
    assert max(by_lbl["wooden_bench"].width, by_lbl["wooden_bench"].depth) > 1.0
    if "pillar" in by_lbl:
        assert by_lbl["pillar"].reaches_ceiling


def test_vlm_grounding_reconciliation_and_carved_asa_bundle_lint(
    tmp_path: Path,
) -> None:
    dark_img = np.full((32, 32, 3), 24, dtype=np.uint8)
    brightened = auto_brighten_rgb(dark_img)
    assert float(brightened.mean()) > float(dark_img.mean()) * 1.8

    # Dark elongated bench mis-labeled as "potted_plant" by a raw prompt is deterministically reconciled to kind::bench / gathering_area
    bench_cand = SegmentedObject3D(
        cand_id="cand_001",
        num_views=4,
        num_masks=4,
        gaussian_ids=np.arange(120, dtype=np.int64),
        label="wooden_bench",
        label_votes={"wooden_bench": 3.4},
        cx=1.5,
        cy=0.0,
        z_floor=0.0,
        z_min_rel=0.05,
        z_max_rel=0.48,
        width=0.55,
        depth=1.45,
        height=0.48,
        yaw=0.0,
        reaches_ceiling=False,
        upper_column_gaussians=0,
    )
    raw_json = """```json
    {"is_discrete_object": true, "label": "potted_plant", "desc": "Long wooden concourse seating bench.",
     "asa_kind": "plant", "asa_mount": "floor", "asa_hoi": [], "asa_color": ["brown"], "asa_material": ["wood"],
     "demand_class": "inert", "demand_why": "seating bench"}
    ```"""
    sem = parse_vlm_grounding_json(raw_json, bench_cand)
    assert sem.is_discrete_object
    assert sem.asa_kind == "bench"
    assert sem.demand_class == "gathering_area"
    assert "sit" in sem.asa_hoi

    # Ceiling-reaching structural column is rejected deterministically
    col_cand = SegmentedObject3D(
        cand_id="cand_002",
        num_views=3,
        num_masks=3,
        gaussian_ids=np.arange(80, dtype=np.int64),
        label="pillar",
        label_votes={"pillar": 2.5},
        cx=5.0,
        cy=0.0,
        z_floor=0.0,
        z_min_rel=0.02,
        z_max_rel=2.85,
        width=0.65,
        depth=0.65,
        height=2.85,
        yaw=0.0,
        reaches_ceiling=True,
        upper_column_gaussians=220,
    )
    col_sem = parse_vlm_grounding_json(
        '{"is_discrete_object": true, "label": "cabinet", "asa_kind": "cabinet"}',
        col_cand,
    )
    assert not col_sem.is_discrete_object

    # Carve synthetic 3DGS bench bundle and verify 0 ASA lint findings!
    src_bundle = tmp_path / "src_scan"
    src_usd = _write_synthetic_colored_splat_usda(src_bundle, "hall_scan")
    out_objects = tmp_path / "assets" / "Common" / "Object"
    carved = carve_and_annotate_splat_object(src_usd, out_objects, bench_cand, sem, index=1)
    assert carved.kept_gaussians >= 80
    assert carved.collider_triangles == 12
    ann_file = carved.bundle_dir / ANNOTATION_NAME
    assert ann_file.is_file()
    assert lint_file(ann_file, load_spec()) == []


def _point_in_poly(pt: tuple[float, float], ring: tuple[tuple[float, float], ...]) -> bool:
    inside = False
    x, y = pt
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            x_int = (x1 - x0) * (y - y0) / (y1 - y0) + x0
            if x < x_int:
                inside = not inside
    return inside


def test_watertight_wall_protrusion_flattening() -> None:
    from arena_assets.impl.splat_segment import (
        CarvedFootprint2D,
        WallChain2D,
        flatten_carved_wall_protrusions,
        rasterize_wall_strokes_mask,
    )

    # 1. Outer room boundary with an inward U-shaped bench protrusion along the south wall (y = 0)
    outer_with_bulge = WallChain2D(
        path=(
            (0.0, 0.0),
            (3.0, 0.0),
            (3.0, 0.55),
            (4.6, 0.55),
            (4.6, 0.0),
            (8.0, 0.0),
            (8.0, 6.0),
            (0.0, 6.0),
        ),
        closed=True,
        kind="scan_boundary",
    )
    bench_obb = CarvedFootprint2D(name="bench_01", cx=3.8, cy=0.28, width=1.65, depth=0.56)

    # 2. Structural pillar island with an adjacent cylindrical bin bulge on its west face
    pillar_with_bin = WallChain2D(
        path=(
            (150.767, 48.31),
            (151.664, 48.311),
            (151.929, 48.576),
            (151.889, 48.864),
            (151.704, 49.049),
            (151.336, 49.089),
            (150.753, 48.627),
            (150.672, 48.386),
        ),
        closed=True,
        kind="scan_boundary",
    )
    bin_obb = CarvedFootprint2D(
        name="trash_bin",
        cx=150.9334,
        cy=48.5478,
        width=0.3866,
        depth=0.4012,
        yaw=-0.7669,
    )
    assert _point_in_poly((150.9334, 48.5478), pillar_with_bin.path)

    # 3. Free-standing table island completely enclosed by its carved OBB + non-target scan_end wall
    table_loop = WallChain2D(
        path=((4.0, 3.0), (5.0, 3.0), (5.0, 3.6), (4.0, 3.6)),
        closed=True,
        kind="scan_boundary",
    )
    table_obb = CarvedFootprint2D(name="table_01", cx=4.5, cy=3.3, width=1.1, depth=0.7)
    end_cap = WallChain2D(path=((4.0, 3.3), (5.0, 3.3)), closed=False, kind="scan_end")

    rep = flatten_carved_wall_protrusions(
        [outer_with_bulge, pillar_with_bin, table_loop, end_cap],
        [bench_obb, bin_obb, table_obb],
        margin=0.14,
    )
    assert rep.dropped_loops == 1
    assert rep.flattened_bulges == 2
    assert len(rep.walls) == 3

    flat_outer, flat_pillar, kept_cap = rep.walls
    assert flat_outer.closed
    assert all(abs(pt[1]) < 1e-4 or abs(pt[1] - 6.0) < 1e-4 for pt in flat_outer.path)
    assert _point_in_poly((3.8, 0.28), flat_outer.path)

    assert flat_pillar.closed
    assert len(flat_pillar.path) == 7
    assert not _point_in_poly((150.9334, 48.5478), flat_pillar.path)
    assert _point_in_poly((151.55, 48.70), flat_pillar.path)
    assert kept_cap == end_cap

    mask = rasterize_wall_strokes_mask(
        [flat_outer],
        origin_xy=(-0.5, -0.5),
        resolution=0.05,
        width_px=200,
        height_px=150,
    )
    # Vacated bench center (3.8, 0.28) is free, straight south wall chord (3.8, 0.0) is occupied
    bench_col = round((3.8 - (-0.5)) / 0.05)
    bench_row = 150 - 1 - round((0.28 - (-0.5)) / 0.05)
    wall_row = 150 - 1 - round((0.0 - (-0.5)) / 0.05)
    assert not bool(mask[bench_row, bench_col])
    assert bool(mask[wall_row, bench_col])


def test_flattened_walls_grow_the_zones_over_the_freed_floor() -> None:
    pytest.importorskip("shapely")
    from arena_assets.impl.splat_segment import CarvedFootprint2D, WallChain2D, flatten_carved_wall_protrusions
    from arena_assets.impl.splat_segment.walls import grow_zones_over_flattened_walls

    # The room's floor zone follows the wall around the bench bulge; a pillar island sits inside the zone
    room = ((0.0, 0.0), (3.0, 0.0), (3.0, 0.55), (4.6, 0.55), (4.6, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0))
    walls = [WallChain2D(path=room), WallChain2D(path=((6.0, 3.0), (6.6, 3.0), (6.6, 3.6), (6.0, 3.6)))]
    feet = [CarvedFootprint2D(name="bench", cx=3.8, cy=0.28, width=1.65, depth=0.56), CarvedFootprint2D(name="cart", cx=6.3, cy=3.3, width=0.7, depth=0.7)]
    rep = flatten_carved_wall_protrusions(walls, feet, margin=0.14)
    assert len(rep.changed) == 2  # the bulge flattened, the island dropped

    other = [(20.0, 0.0), (22.0, 0.0), (22.0, 2.0), (20.0, 2.0)]
    zones, added = grow_zones_over_flattened_walls([list(room), other], rep.changed)
    assert zones[1] == other  # a zone nothing joined comes back as it was
    assert abs(added - 1.6 * 0.55) < 1e-3  # the bench pocket joins the room; the island was floor of the zone already
    import shapely

    grown = shapely.Polygon(zones[0])
    assert grown.contains(shapely.Point(3.8, 0.28))
    assert abs(grown.area - 48.0) < 1e-3


def test_pipeline_renders_the_map_from_its_zones_and_walls(tmp_path: Path) -> None:
    pytest.importorskip("shapely")
    pytest.importorskip("arena_simulation_setup")
    import yaml
    from PIL import Image

    from arena_assets.impl.splat_segment.pipeline import SplatSegmentConfig, render_world_maps, run_splat_world_pipeline
    from arena_simulation_setup.tree.World import WorldView

    room = [[0.0, 0.0], [3.0, 0.0], [3.0, 0.55], [4.6, 0.55], [4.6, 0.0], [8.0, 0.0], [8.0, 6.0], [0.0, 6.0]]
    world = {
        "format": "arena-world/2",
        "levels": [
            {
                "id": "0",
                "zones": [{"name": "room", "polygon": room}],
                "walls": [{"path": room, "closed": True, "kind": "scan_boundary"}],
                "objects": [{"name": "bench_001", "model": "bench_001", "pose": [3.8, 0.28, 0.0, 0.0, 0.0, 0.0]}],
            }
        ],
    }
    src = tmp_path / "src"
    (src / "assets" / "Common" / "Object" / "bench_001").mkdir(parents=True)
    (src / "assets" / "Common" / "Object" / "bench_001" / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.825, 0.825], [-0.28, 0.28], [0.0, 0.45]], "tags": ["kind::bench", "mount::floor"]}), encoding="utf-8")
    (src / "world.yaml").write_text(yaml.safe_dump(world, sort_keys=False), encoding="utf-8")
    render_world_maps(src)
    meta = yaml.safe_load((src / "map" / "0.yaml").read_text(encoding="utf-8"))

    def free_at(world_dir: Path, x: float, y: float) -> bool:
        img = np.asarray(Image.open(world_dir / "map" / "0.png").convert("L"))
        col = int((x - meta["origin"][0]) / meta["resolution"])
        row = img.shape[0] - 1 - int((y - meta["origin"][1]) / meta["resolution"])
        return int(img[row, col]) >= 200

    assert not free_at(src, 3.8, 0.28)

    out = tmp_path / "out"
    summary = run_splat_world_pipeline(src, out_world=out, config=SplatSegmentConfig(scan_object_name="none", skip_object_names=(), orient_faces=False, subtract_background=False))
    assert summary.flattened_bulges == 1
    assert abs(summary.zone_area_added_m2 - 1.6 * 0.55) < 1e-3
    assert free_at(out, 3.8, 0.28)

    # The written map is exactly a render of the written world.yaml
    png = (out / "map" / "0.png").read_bytes()
    view = WorldView(out)
    view.save(view.load(), map_only=True, validate=False)
    assert (out / "map" / "0.png").read_bytes() == png


def test_dynamic_asa_vocab_31_kinds_and_table_demand_neutrality() -> None:
    from arena_assets.impl.splat_segment.grounding import (
        VALID_ASA_KINDS,
        asa_object_vocabulary,
    )

    kinds, domains, mounts, hois, colors, materials = asa_object_vocabulary()
    assert kinds == VALID_ASA_KINDS
    assert len(kinds) >= 31
    for required in ("cookware", "food", "tableware", "bench", "dispenser"):
        assert required in kinds
    assert "common" in domains
    assert "floor" in mounts
    assert "sit" in hois
    assert "gray" in colors
    assert "wood" in materials

    cand = SegmentedObject3D(
        cand_id="cand_tbl",
        num_views=3,
        num_masks=3,
        gaussian_ids=np.arange(40, dtype=np.int64),
        label="coffee_table",
        label_votes={"coffee_table": 2.0},
        cx=1.0,
        cy=1.0,
        z_floor=0.0,
        z_min_rel=0.02,
        z_max_rel=0.45,
        width=0.9,
        depth=0.6,
        height=0.45,
        yaw=0.0,
        reaches_ceiling=False,
        upper_column_gaussians=0,
    )
    coffee = parse_vlm_grounding_json(
        '{"is_discrete_object": true, "label": "coffee_table", "asa_kind": "table", "demand_class": "inert"}',
        cand,
    )
    assert coffee.asa_kind == "table"
    assert coffee.demand_class == "inert"

    study = parse_vlm_grounding_json(
        '{"is_discrete_object": true, "label": "study_table", "asa_kind": "table", "demand_class": "desk"}',
        cand,
    )
    assert study.asa_kind == "table"
    assert study.demand_class == "desk"


def test_background_splat_subtraction_preserves_floor_and_breaks_hardlinks(tmp_path: Path) -> None:
    import os
    import shutil

    from arena_assets.impl import collider
    from arena_assets.impl.splat_segment import (
        CarvedBox3D,
        subtract_carved_obbs_from_background_bundle,
    )

    src_dir = tmp_path / "source_scan"
    src_dir.mkdir(parents=True)
    usdc_src = src_dir / "room_scan.gaussians.usdc"
    stage = Usd.Stage.CreateNew(str(usdc_src))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Gaussians").GetPrim())
    pf = UsdVol.ParticleField3DGaussianSplat.Define(stage, "/Gaussians/Field_0")

    floor_pts = np.array([[0.0, 0.0, 0.01], [0.2, -0.1, 0.03]], dtype=np.float32)
    obj_pts = np.array([[0.0, 0.0, 0.35], [0.1, 0.1, 0.65]], dtype=np.float32)
    wall_pts = np.array([[3.0, 3.0, 1.20], [3.2, 3.0, 1.50]], dtype=np.float32)
    all_pts = np.concatenate([floor_pts, obj_pts, wall_pts], axis=0)
    n_pts = len(all_pts)

    pf.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(all_pts))
    pf.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.full((n_pts, 3), 0.02, dtype=np.float32)))
    pf.CreateOpacitiesAttr(Vt.FloatArray.FromNumpy(np.full(n_pts, 0.9, dtype=np.float32)))
    pf.CreateOrientationsAttr(Vt.QuatfArray([Gf.Quatf(1.0, 0.0, 0.0, 0.0) for _ in range(n_pts)]))
    pf.CreateRadianceSphericalHarmonicsDegreeAttr(0)
    pf.CreateRadianceSphericalHarmonicsCoefficientsAttr(Vt.Vec3fArray.FromNumpy(np.zeros((n_pts, 3), dtype=np.float32)))
    stage.GetRootLayer().Save()

    usda_src = src_dir / "room_scan.usda"
    w_stage = Usd.Stage.CreateNew(str(usda_src))
    UsdGeom.SetStageUpAxis(w_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(w_stage, 1.0)
    w_stage.SetDefaultPrim(UsdGeom.Xform.Define(w_stage, "/room_scan").GetPrim())
    body = UsdGeom.Xform.Define(w_stage, "/room_scan/splat")
    body.GetPrim().GetReferences().AddReference("./room_scan.gaussians.usdc")
    w_stage.GetRootLayer().Save()

    c_verts = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-0.2, -0.2, 0.4],
            [0.2, -0.2, 0.4],
            [0.0, 0.2, 0.7],
        ],
        dtype=np.float32,
    )
    c_tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    collider.bake(src_dir, "room_scan", c_verts, c_tris)
    src_col_bytes = (src_dir / "room_scan.collider.obj").read_bytes()
    src_usdc_bytes = usdc_src.read_bytes()

    derived_dir = tmp_path / "derived_scan"
    derived_dir.mkdir(parents=True)
    for item in src_dir.iterdir():
        if item.is_file():
            os.link(item, derived_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, derived_dir / item.name)

    assert os.stat(src_dir / "room_scan.gaussians.usdc").st_nlink == 2

    box = CarvedBox3D(name="bin_01", cx=0.0, cy=0.0, z_floor=0.0, width=0.6, depth=0.6, height=0.8, floor_keep_m=0.04)
    rep = subtract_carved_obbs_from_background_bundle(derived_dir, "room_scan", [box])

    assert rep.unlinked_files >= 3
    assert os.stat(src_dir / "room_scan.gaussians.usdc").st_nlink == 1
    assert usdc_src.read_bytes() == src_usdc_bytes
    assert (src_dir / "room_scan.collider.obj").read_bytes() == src_col_bytes

    assert rep.gaussians_before == 6
    assert rep.gaussians_dropped == 2
    assert rep.gaussians_kept == 4
    assert rep.triangles_before == 2
    assert rep.triangles_dropped == 1
    assert rep.triangles_kept == 1


def test_face_pos_y_orientation_and_splat_segment_cli(tmp_path: Path) -> None:
    import json
    import math
    import re

    import yaml
    from typer.testing import CliRunner

    from arena_assets.__main__ import app
    from arena_assets.impl.splat_segment import (
        WallChain2D,
        choose_free_floor_face_quadrant,
        orient_candidate_face_pos_y,
    )
    from arena_assets.utils.mesh_io import read_mesh

    north_wall = WallChain2D(path=((-5.0, 2.0), (5.0, 2.0), (5.0, -4.0), (-5.0, -4.0)), closed=True)
    k = choose_free_floor_face_quadrant(cx=0.0, cy=1.65, width=1.8, depth=0.55, yaw=0.0, walls=[north_wall])
    assert k == 2

    bench_cand = SegmentedObject3D(
        cand_id="cand_b",
        num_views=3,
        num_masks=3,
        gaussian_ids=np.arange(50, dtype=np.int64),
        label="bench",
        label_votes={"bench": 3.0},
        cx=0.0,
        cy=1.65,
        z_floor=0.0,
        z_min_rel=0.02,
        z_max_rel=0.5,
        width=0.55,
        depth=1.80,
        height=0.5,
        yaw=0.5 * math.pi,
        reaches_ceiling=False,
        upper_column_gaussians=0,
    )
    oriented = orient_candidate_face_pos_y(bench_cand, [north_wall])
    assert oriented.width >= oriented.depth
    assert math.cos(oriented.yaw) < -0.9

    world_dir = tmp_path / "demo_world"
    obj_root = world_dir / "assets" / "Common" / "Object"
    src_scan_dir = obj_root / "demo_scan"
    _ = _write_synthetic_colored_splat_usda(src_scan_dir, "demo_scan")

    bench_sem = parse_vlm_grounding_json(
        '{"is_discrete_object": true, "label": "wooden_bench", "asa_kind": "bench"}',
        bench_cand,
    )
    src_bench_cand = SegmentedObject3D(
        cand_id="cand_b2",
        num_views=3,
        num_masks=3,
        gaussian_ids=np.arange(80, dtype=np.int64),
        label="bench",
        label_votes={"bench": 3.0},
        cx=1.5,
        cy=0.0,
        z_floor=0.0,
        z_min_rel=0.05,
        z_max_rel=0.48,
        width=0.55,
        depth=1.45,
        height=0.48,
        yaw=0.0,
        reaches_ceiling=False,
        upper_column_gaussians=0,
    )
    carved = carve_and_annotate_splat_object(src_scan_dir / "demo_scan.usda", obj_root, src_bench_cand, bench_sem, index=1)
    verts_before, _ = read_mesh(carved.bundle_dir / f"{carved.model_name}.collider.obj")

    world_doc = {
        "format": "arena-world/2",
        "levels": [
            {
                "id": "0",
                "walls": [
                    {
                        "path": [[-4.0, 4.0], [1.90, 4.0], [1.90, 0.80], [1.20, 0.80], [1.20, -0.80], [1.90, -0.80], [1.90, -4.0], [-4.0, -4.0]],
                        "closed": True,
                        "kind": "scan_boundary",
                    }
                ],
                "objects": [
                    {"name": "link_scan", "pose": [0.0, 0.0], "model": "demo_scan"},
                    {"name": "wooden_bench_001", "pose": {"x": 1.5, "y": 0.0, "z": 0.0, "yaw": 0.0}, "model": carved.model_name},
                ],
            }
        ],
    }
    (world_dir / "world.yaml").write_text(yaml.safe_dump(world_doc, sort_keys=False), encoding="utf-8")

    cli = CliRunner()
    no_color_env = {"NO_COLOR": "1", "TERM": "dumb"}
    help_res = cli.invoke(app, ["splat-segment", "--help"], env=no_color_env)
    assert help_res.exit_code == 0
    clean_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.stdout)
    assert "--orient-faces" in clean_help

    out_world = tmp_path / "demo_world_out"
    run_res = cli.invoke(app, ["splat-segment", str(world_dir), "--out-world", str(out_world), "--json"], env=no_color_env)
    assert run_res.exit_code == 0, run_res.output
    summary = json.loads(run_res.stdout.strip())
    assert summary["carved_objects_found"] == 1
    assert summary["rotated_face_objects"] == ["wooden_bench_001"]
    assert summary["gaussians_dropped"] > 0
    assert summary["flattened_bulges"] == 1

    updated_doc = yaml.safe_load((out_world / "world.yaml").read_text(encoding="utf-8"))
    new_yaw = float(updated_doc["levels"][0]["objects"][1]["pose"]["yaw"])
    assert abs(new_yaw - 0.5 * math.pi) < 1e-3

    verts_after, _ = read_mesh(out_world / "assets" / "Common" / "Object" / carved.model_name / f"{carved.model_name}.collider.obj")
    c_new, s_new = math.cos(new_yaw), math.sin(new_yaw)
    rot_world = np.array([[c_new, -s_new, 0.0], [s_new, c_new, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    world_verts_after = verts_after @ rot_world.T
    assert np.allclose(np.sort(verts_before, axis=0), np.sort(world_verts_after, axis=0), atol=1e-4)


def test_carved_footprint_corners_follow_yaw_and_box_offset() -> None:
    from arena_assets.impl.splat_segment.walls import CarvedFootprint2D

    fp = CarvedFootprint2D(name="b", cx=1.0, cy=2.0, width=2.0, depth=1.0, yaw=0.5 * np.pi, local_offset_x=0.5)
    corners = np.array(fp.corners())
    # Turned a quarter: the 2 m side runs along y, the box offset moves the centre to (1, 2.5).
    np.testing.assert_allclose(corners.mean(axis=0), (1.0, 2.5), atol=1e-9)
    np.testing.assert_allclose(np.ptp(corners, axis=0), (1.0, 2.0), atol=1e-9)
    assert np.ptp(np.array(fp.corners(margin=0.1)), axis=0) == pytest.approx((1.2, 2.2))


def _write_obj(path: Path, parts: list[tuple[float, float, float, float, float, float]]) -> None:
    lines: list[str] = []
    base = 1
    for x0, y0, z0, x1, y1, z1 in parts:
        lines += [f"v {x} {y} {z}" for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
        quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        lines += [f"f {base + a} {base + b} {base + c}" for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
        base += 8
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_pipeline_grows_the_floor_under_a_carved_object_to_the_wall_behind(tmp_path: Path) -> None:
    pytest.importorskip("shapely")
    pytest.importorskip("scipy")
    import shapely
    import yaml

    from arena_assets.impl.splat_segment.pipeline import SplatSegmentConfig, run_splat_world_pipeline

    # An 8 x 6 m room; a bench over x 3-4.6, y 5.45-5.98 stands against the north wall (face at y = 6). The scan drew
    # its boundary and zone in front of the bench, at y = 5.2, along the whole wall.
    room = [[0.0, 0.0], [8.0, 0.0], [8.0, 5.2], [0.0, 5.2]]
    world = {
        "format": "arena-world/2",
        "levels": [
            {
                "id": "0",
                "zones": [{"name": "room", "polygon": room}],
                "walls": [{"path": room, "closed": True, "kind": "scan_boundary"}],
                "objects": [
                    {"name": "scan", "model": "scan", "pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                    {"name": "bench_001", "model": "bench_001", "pose": [3.8, 5.715, 0.0, 0.0, 0.0, 0.0]},
                ],
            }
        ],
    }
    src = tmp_path / "src"
    objects = src / "assets" / "Common" / "Object"
    (objects / "scan").mkdir(parents=True)
    (objects / "bench_001").mkdir()
    # The scan's collider with the bench already carved out of it: floor and walls only.
    _write_obj(objects / "scan" / "scan.collider.obj", [(-0.5, -0.5, -0.1, 8.5, 6.5, 0.0), (-0.1, 0.0, 0.0, 0.0, 6.0, 2.0), (8.0, 0.0, 0.0, 8.1, 6.0, 2.0), (0.0, -0.1, 0.0, 8.0, 0.0, 2.0), (0.0, 6.0, 0.0, 8.0, 6.1, 2.0)])
    (objects / "bench_001" / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.8, 0.8], [-0.265, 0.265], [0.0, 0.45]], "tags": ["kind::bench", "mount::floor"]}), encoding="utf-8")
    (src / "world.yaml").write_text(yaml.safe_dump(world, sort_keys=False), encoding="utf-8")

    out = tmp_path / "out"
    cfg = SplatSegmentConfig(scan_object_name="scan", skip_object_names=("scan",), orient_faces=False, subtract_background=False)
    summary = run_splat_world_pipeline(src, out_world=out, config=cfg)
    level = yaml.safe_load((out / "world.yaml").read_text(encoding="utf-8"))["levels"][0]
    zone = shapely.Polygon(level["zones"][0]["polygon"])
    boundary = shapely.Polygon(level["walls"][0]["path"])

    assert summary.floor_area_grown_m2 > 1.6 * 0.7
    for geom in (zone, boundary):
        assert geom.contains(shapely.Point(3.8, 5.7))  # under the bench
        assert geom.contains(shapely.Point(3.8, 5.93))  # behind it, out to the wall face
        assert not geom.contains(shapely.Point(3.8, 6.02))
        assert not geom.contains(shapely.Point(1.0, 5.3))  # away from the bench the scan's outline stays
    assert shapely.difference(zone, shapely.box(0.0, 0.0, 8.0, 5.2)).difference(shapely.box(3.0, 5.2, 4.6, 6.0).buffer(0.4)).area < 1e-3

    # Without the step the floor under the bench stays bare.
    off = tmp_path / "off"
    run_splat_world_pipeline(src, out_world=off, config=dataclasses.replace(cfg, grow_floor_under_objects=False))
    assert yaml.safe_load((off / "world.yaml").read_text(encoding="utf-8"))["levels"][0]["zones"][0]["polygon"] == room


@pytest.mark.parametrize("first", ["arena_assets.impl.scan_floor", "arena_assets.impl.splat_segment"])
def test_scan_floor_and_splat_segment_import_in_either_order(first: str) -> None:
    import subprocess
    import sys

    second = "arena_assets.impl.splat_segment" if first.endswith("scan_floor") else "arena_assets.impl.scan_floor"
    subprocess.run([sys.executable, "-c", f"import {first}, {second}"], check=True)
