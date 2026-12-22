"""CLI command for scan-agnostic 3DGS world segmentation, Face.POS_Y orientation, background subtraction, and wall flattening."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

HELP = """Turn a 3D Gaussian Splatting scan into an Arena world, or refine and post-process an already segmented one.

With --detect, WORLD_DIR is a scan bundle (world.yaml with zones and walls, the scan splat and its collider mesh under assets/Common/Object/) and --out-world receives the world: local floor elevation, a floor orthomosaic and its 0.30 m tactile guidance strips, virtual cameras along the walkable medial axis, Grounding DINO + SAM 2 + SigLIP detections lifted onto the Gaussians and fused across views, each 3D candidate classified by a local VLM at LLM_API_ENDPOINT, the objects carved into ASA-tagged bundles, then the post-processing below. All models run on this machine; scan crops go only to a local or private-network endpoint unless --allow-remote-vlm is given. Stages are cached in --work-dir and reused with --resume.

Post-processing (also on its own, without --detect): orients carved 3DGS object bundles so Face.POS_Y points into walkable free floor, breaks any shared asset hardlinks before writing derived files, subtracts above-floor carved object OBBs from the background .gaussians.usdc splat and .collider.obj mesh while preserving the floor slab underneath, flattens U-shaped scan_boundary wall protrusions water-tightly, and optionally extracts 4-rib tactile guidance polylines from a floor orthomosaic."""

EPILOG = """Examples: LLM_API_ENDPOINT=http://localhost:4000 arena-assets splat-segment ./scans/hall --detect --out-world ./worlds/hall --vlm-model qwen
arena-assets splat-segment ./worlds/concourse_v4 --dry-run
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
        str | None,
        typer.Option("--scan-object", help="Object name of the background scene splat in world.yaml (with --detect default: the only object whose bundle has a splat and a collider mesh; without: link_scan)"),
    ] = None,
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
    detect: Annotated[
        bool,
        typer.Option("--detect", help="WORLD_DIR is a scan bundle: detect, ground, and carve its objects and tactile strips into --out-world first"),
    ] = False,
    work_dir: Annotated[
        Path | None,
        typer.Option("--work-dir", help="With --detect: where stage outputs and the report go (default: <out-world>.detect beside it)"),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="With --detect: reuse the stages already in --work-dir for the same scan and settings"),
    ] = False,
    level: Annotated[
        int,
        typer.Option("--level", help="With --detect: index of the world.yaml level holding the scan"),
    ] = 0,
    device: Annotated[
        str | None,
        typer.Option("--device", help="With --detect: torch device for rendering and the 2D models (default: cuda when available)"),
    ] = None,
    detector_model: Annotated[
        str,
        typer.Option("--detector-model", help="With --detect: Grounding DINO model id"),
    ] = "IDEA-Research/grounding-dino-base",
    segmenter_model: Annotated[
        str,
        typer.Option("--segmenter-model", help="With --detect: SAM 2 model id"),
    ] = "facebook/sam2.1-hiera-large",
    embedder_model: Annotated[
        str,
        typer.Option("--embedder-model", help="With --detect: SigLIP model id"),
    ] = "google/siglip-base-patch16-384",
    vlm_model: Annotated[
        str,
        typer.Option("--vlm-model", help="With --detect: model name the LLM_API_ENDPOINT server serves"),
    ] = "Qwen/Qwen2.5-VL-7B-Instruct",
    classes: Annotated[
        str | None,
        typer.Option("--classes", help="With --detect: Grounding DINO class phrases separated by ' . ' (default: facility furniture and fixtures)"),
    ] = None,
    camera_spacing: Annotated[
        float,
        typer.Option("--camera-spacing", help="With --detect: meters between virtual camera spots along the medial axis"),
    ] = 4.2,
    image_size: Annotated[
        int,
        typer.Option("--image-size", help="With --detect: virtual camera image size in pixels"),
    ] = 768,
    tactile: Annotated[
        bool,
        typer.Option("--tactile/--no-tactile", help="With --detect: search the floor orthomosaic for tactile guidance strips"),
    ] = True,
    candidates_only: Annotated[
        bool,
        typer.Option("--candidates-only", help="With --detect: stop after the 3D candidates, before the VLM; start the VLM and rerun with --resume to finish (for a GPU too small for both at once)"),
    ] = False,
    allow_remote_vlm: Annotated[
        bool,
        typer.Option("--allow-remote-vlm", help="With --detect: allow an LLM_API_ENDPOINT outside this machine and the private network (sends scan crops there)"),
    ] = False,
) -> None:
    """Run scan detection (--detect), then 3DGS world Face.POS_Y orientation, background OBB subtraction, and watertight wall flattening."""
    from arena_assets.impl.splat_segment.pipeline import SplatSegmentConfig, run_splat_world_pipeline

    if not (world_dir / "world.yaml").is_file():
        raise _fail(f"{world_dir}/world.yaml does not exist")

    if detect:
        if out_world is None:
            raise _fail("--detect needs --out-world (the scan bundle is never modified)")
        if dry_run or tactile_ortho is not None:
            raise _fail("--detect renders its own orthomosaic and always writes: drop --dry-run and --tactile-ortho")
        _run_detect(
            world_dir,
            out_world,
            work_dir or out_world.parent / f"{out_world.name}.detect",
            resume=resume,
            candidates_only=candidates_only,
            as_json=as_json,
            allow_remote_vlm=allow_remote_vlm,
            post=SplatSegmentConfig(xy_margin_m=xy_margin, floor_keep_m=floor_keep, wall_margin_m=wall_margin, orient_faces=orient_faces, subtract_background=subtract_background, flatten_walls=flatten_walls),
            detect_kw={
                "level_index": level,
                "scan_object": scan_object,
                "device": device,
                "detector": detector_model,
                "segmenter": segmenter_model,
                "embedder": embedder_model,
                "vlm_model": vlm_model,
                "tactile": tactile,
                "camera_spacing_m": camera_spacing,
                "image_size": image_size,
                **({"classes": classes} if classes else {}),
            },
        )
        return

    scan_name = scan_object or "link_scan"
    skip_names = (scan_name, ceiling_object) if ceiling_object else (scan_name,)
    cfg = SplatSegmentConfig(
        scan_object_name=scan_name,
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


def _run_detect(scan_dir: Path, out_world: Path, work_dir: Path, *, resume: bool, candidates_only: bool, as_json: bool, allow_remote_vlm: bool, post: object, detect_kw: dict[str, object]) -> None:
    from arena_assets.impl.splat_segment.detect import DetectConfig, ScanDetector
    from arena_assets.impl.splat_segment.pipeline import SplatSegmentConfig
    from arena_assets.impl.splat_segment.vlm import EndpointError, OpenAiChatVlm, resolve_endpoint

    assert isinstance(post, SplatSegmentConfig)
    try:
        cfg = DetectConfig(**detect_kw)  # type: ignore[arg-type]
        vlm = None
        if not candidates_only:
            vlm = OpenAiChatVlm(resolve_endpoint(allow_remote=allow_remote_vlm), cfg.vlm_model)
            vlm.check()
        log = (lambda _msg: None) if as_json else (lambda msg: typer.echo(msg, err=True))
        summary = ScanDetector(scan_dir, out_world, work_dir, cfg, vlm=vlm, resume=resume, post_config=post, log=log).run(candidates_only=candidates_only)
    except (EndpointError, FileNotFoundError, ValueError) as exc:
        raise _fail(str(exc)) from None
    if as_json:
        typer.echo(json.dumps(summary.to_json(), default=str))
        return
    if candidates_only:
        typer.echo(f"splat-segment --detect --candidates-only: candidates={summary.candidates} tactile_paths={summary.tactile_paths} ({summary.tactile_length_m} m) work_dir={summary.work_dir}; start the VLM and rerun with --resume")
        return
    kinds: dict[str, int] = {}
    for obj in summary.carved:
        kinds[str(obj["asa_kind"])] = kinds.get(str(obj["asa_kind"]), 0) + 1
    typer.echo(f"splat-segment --detect: world={summary.world_dir} candidates={summary.candidates} carved={len(summary.carved)} {dict(sorted(kinds.items()))} tactile_paths={summary.tactile_paths} ({summary.tactile_length_m} m) report={summary.work_dir / 'report.json'}")


def add_to_cmd(cmd: typer.Typer) -> None:
    _ = cmd.command("splat-segment", help=HELP, epilog=EPILOG, no_args_is_help=True)(splat_segment_command)
