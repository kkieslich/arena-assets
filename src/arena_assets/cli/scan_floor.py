"""CLI command that grows a scanned world's walkable floor out to its collider's faces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

HELP = """Grow the walkable floor of a scanned world out to the faces of its scan collider.

A scan pipeline that keeps its floor outline off every collider face leaves passages narrower in the map than they are.
For each level, the floor the closed scan_boundary loops outline grows by 0.15 m, and up to 0.30 m where the collider
shows a face within reach, so it ends at that face: over the collider's floor (and the rounded foot of a face), never
through a face at walking height, across a step edge, another wall, or a stair or escalator. The zones take the new
floor beside them; the loops are traced again on the new outline; the maps are rendered again from world.yaml.

WORLD_DIR is read and left as it is; OUT_WORLD receives the fixed world (assets hard-linked, never written)."""

EPILOG = "Example: arena-assets scan-floor ./worlds/smu_scis1 ./worlds/smu_scis1_floor --report floor.json"


def scan_floor_command(
    world_dir: Annotated[Path, typer.Argument(help="Arena world directory: world.yaml, the scan bundles (kind::splat) under assets/Common/Object/")],
    out_world: Annotated[Path, typer.Argument(help="New directory for the fixed world")],
    level: Annotated[list[str] | None, typer.Option("--level", help="Level id to fix (repeat; default: every level)")] = None,
    report: Annotated[Path | None, typer.Option("--report", help="Write the per-level summary as JSON to this file")] = None,
) -> None:
    from arena_assets.impl.scan_floor import fix_world, stage_world, write_world_yaml
    from arena_assets.impl.splat_segment.pipeline import render_world_maps

    if not (world_dir / "world.yaml").is_file():
        typer.echo(f"arena-assets scan-floor: {world_dir} has no world.yaml", err=True)
        raise typer.Exit(1)
    if out_world.exists():
        typer.echo(f"arena-assets scan-floor: {out_world} exists", err=True)
        raise typer.Exit(1)
    stage_world(world_dir, out_world)
    doc, fixes = fix_world(out_world, levels=level)
    write_world_yaml(out_world, doc)
    if (out_world / "map").is_dir():
        render_world_maps(out_world)
    summary = [fix.summary() for fix in fixes]
    for row in summary:
        typer.echo(f"level {row['level']}: floor {row['floor_m2_before']} -> {row['floor_m2_after']} m2, {len(row['zones_grown'])} zones grown, {row['walls_replaced']} boundary loops replaced by {row['walls_retraced']}")
    if report is not None:
        report.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def add_to_cmd(cmd: typer.Typer) -> None:
    _ = cmd.command("scan-floor", help=HELP, epilog=EPILOG, no_args_is_help=True)(scan_floor_command)
