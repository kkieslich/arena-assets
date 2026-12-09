"""CLI command for scan-agnostic 3DGS world segmentation, Face.POS_Y orientation, background subtraction, and wall flattening."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

HELP = """Refine and post-process a segmented 3D Gaussian Splatting Arena world directory.

Orients carved 3DGS object bundles so Face.POS_Y points into walkable free floor, breaks any shared asset hardlinks before writing derived files, subtracts above-floor carved object OBBs from the background .gaussians.usdc splat and .collider.obj mesh while preserving the floor slab underneath, flattens U-shaped scan_boundary wall protrusions water-tightly, and optionally extracts 4-rib tactile guidance polylines from a floor orthomosaic."""

EPILOG = """Examples: arena-assets splat-segment ./worlds/concourse_v4 --dry-run
arena-assets splat-segment ./worlds/concourse_raw --out-world ./worlds/concourse_v4 --scan-object link_scan --floor-keep 0.04"""


def _fail(message: str) -> typer.Exit:
    typer.echo(f"arena-assets splat-segment: {message}", err=True)
    return typer.Exit(1)


def splat_segment_command(
    world_dir: Annotated[Path, typer.Argument(help="Arena world directory holding world.yaml and assets/Common/Object/")],
    out_world: Annotated[
        Path | None,
        typer.Option("--out-world", help="Optional output world directory (copies WORLD_DIR and breaks hardlinks before writing)"),
    ] = None,
    scan_object: Annotated[
        str,
        typer.Option("--scan-object", help="Object name of the background scene splat in world.yaml"),
    ] = "link_scan",
    ceiling_object: Annotated[
        str,
        typer.Option("--ceiling-object", help="Optional ceiling splat object name skipped during object carving"),
    ] = "link_ceiling",
    xy_margin: Annotated[
        float,
        typer.Option("--xy-margin", help="Horizontal OBB expansion in meters when subtracting carved objects from background splat"),
    ] = 0.06,
    floor_keep: Annotated[
        float,
        typer.Option("--floor-keep", help="Height above local floor z preserved in the background splat and collider"),
    ] = 0.04,
    wall_margin: Annotated[
        float,
        typer.Option("--wall-margin", help="Horizontal OBB expansion in meters when flattening scan_boundary wall protrusions"),
    ] = 0.14,
    orient_faces: Annotated[
        bool,
        typer.Option("--orient-faces/--no-orient-faces", help="Orient carved object yaws so Face.POS_Y points into walkable free floor"),
    ] = True,
    subtract_background: Annotated[
        bool,
        typer.Option("--subtract-background/--no-subtract-background", help="Subtract carved object OBBs from background .gaussians.usdc and .collider.obj"),
    ] = True,
    flatten_walls: Annotated[
        bool,
        typer.Option("--flatten-walls/--no-flatten-walls", help="Water-tightly flatten scan_boundary wall protrusions around carved objects"),
    ] = True,
    tactile_ortho: Annotated[
        Path | None,
        typer.Option("--tactile-ortho", help="Optional top-down floor orthomosaic PNG for 4-rib tactile strip extraction"),
    ] = None,
    tactile_origin_x: Annotated[
        float,
        typer.Option("--tactile-origin-x", help="World X of orthomosaic left edge in meters"),
    ] = 0.0,
    tactile_origin_y: Annotated[
        float,
        typer.Option("--tactile-origin-y", help="World Y of orthomosaic top edge in meters"),
    ] = 0.0,
    tactile_res: Annotated[
        float,
        typer.Option("--tactile-res", help="Orthomosaic pixel size in meters"),
    ] = 0.02,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Inspect and report planned rotations, background drops, and wall flattenings without writing"),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit summary as a single JSON object"),
    ] = False,
) -> None:
    """Run scan-agnostic 3DGS world Face.POS_Y orientation, background OBB subtraction, and watertight wall flattening."""
    from arena_assets.impl.splat_segment.pipeline import SplatSegmentConfig, run_splat_world_pipeline

    if not (world_dir / "world.yaml").is_file():
        raise _fail(f"{world_dir}/world.yaml does not exist")

    skip_names = (scan_object, ceiling_object) if ceiling_object else (scan_object,)
    cfg = SplatSegmentConfig(
        scan_object_name=scan_object,
        skip_object_names=skip_names,
        xy_margin_m=xy_margin,
        floor_keep_m=floor_keep,
        wall_margin_m=wall_margin,
        orient_faces=orient_faces,
        subtract_background=subtract_background,
        flatten_walls=flatten_walls,
        dry_run=dry_run,
    )
    try:
        summary = run_splat_world_pipeline(
            world_dir,
            out_world=out_world,
            config=cfg,
            tactile_ortho_png=tactile_ortho,
            tactile_origin_xy=(tactile_origin_x, tactile_origin_y),
            tactile_res_m=tactile_res,
        )
    except Exception as exc:
        raise _fail(str(exc)) from None

    payload = {**asdict(summary), "world_dir": str(summary.world_dir), "rotated_face_objects": list(summary.rotated_face_objects)}
    if as_json:
        typer.echo(json.dumps(payload))
        return

    mode = "dry-run" if summary.dry_run else "applied"
    typer.echo(f"splat-segment ({mode}): world={summary.world_dir} objects={summary.carved_objects_found} rotated_faces={len(summary.rotated_face_objects)} gaussians_dropped={summary.gaussians_dropped} triangles_dropped={summary.triangles_dropped} flattened_bulges={summary.flattened_bulges}")


def add_to_cmd(cmd: typer.Typer) -> None:
    _ = cmd.command("splat-segment", help=HELP, epilog=EPILOG, no_args_is_help=True)(splat_segment_command)
