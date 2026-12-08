"""Scan-agnostic open-vocabulary 3D Gaussian Splatting object segmentation, tactile guidance extraction, and ASA bundle emission."""

from __future__ import annotations

from arena_assets.impl.splat_segment.cameras import (
    FloorElevationGrid,
    PlannedCamera,
    estimate_floor_elevation_grid,
    plan_medial_cameras,
)
from arena_assets.impl.splat_segment.grounding import (
    CarvedBundleResult,
    GroundedSemantics,
    VlmGroundingFn,
    auto_brighten_rgb,
    build_asa_tags,
    carve_and_annotate_splat_object,
    parse_vlm_grounding_json,
    sanitize_slug,
    world_to_bundle_transform,
)
from arena_assets.impl.splat_segment.lifting import (
    ClusterConfig,
    MaskObservation2D,
    SegmentedObject3D,
    fuse_multiview_clusters,
    lift_view_masks,
    oriented_bbox_2d,
)
from arena_assets.impl.splat_segment.tactile import (
    TactileConfig,
    TactilePolyline,
    compute_tactile_rib_response,
    extract_tactile_polylines,
)

__all__ = [
    "CarvedBundleResult",
    "ClusterConfig",
    "FloorElevationGrid",
    "GroundedSemantics",
    "MaskObservation2D",
    "PlannedCamera",
    "SegmentedObject3D",
    "TactileConfig",
    "TactilePolyline",
    "VlmGroundingFn",
    "auto_brighten_rgb",
    "build_asa_tags",
    "carve_and_annotate_splat_object",
    "compute_tactile_rib_response",
    "estimate_floor_elevation_grid",
    "extract_tactile_polylines",
    "fuse_multiview_clusters",
    "lift_view_masks",
    "oriented_bbox_2d",
    "parse_vlm_grounding_json",
    "plan_medial_cameras",
    "sanitize_slug",
    "world_to_bundle_transform",
]
