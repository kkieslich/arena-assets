"""Turn a 3DGS scan bundle into an Arena world: floor and tactile strips, multi-view open-vocabulary object detection, VLM grounding, and carving.

Stages (each cached in the work directory, reused with ``resume``):

1. floor: local floor elevation ``z_floor(x, y)`` from the scan's collider mesh;
2. ortho: a top-down RGB orthomosaic of the floor slab;
3. tactile: 0.30 m tactile guidance strips on the orthomosaic (Gabor bank + SigLIP check);
4. candidates: virtual cameras along the walkable medial axis, Grounding DINO boxes, SAM 2 masks, SigLIP embeddings,
   masks lifted onto the Gaussians and fused across views into 3D object candidates, with crops and SigLIP priors;
5. grounding: each candidate classified by a local VLM (``LLM_API_ENDPOINT``) and reconciled with priors and 3D size;
6. world: the scan copied to the output world, accepted objects carved into ASA bundles and added to ``world.yaml``
   with the tactile strips, then ``run_splat_world_pipeline`` (faces, background subtraction, wall flattening).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs
import numpy as np
import yaml
from PIL import Image, ImageDraw

from arena_assets.impl.collider_gen.gaussians import GaussianSet
from arena_assets.impl.collider_gen.render import GpuGaussianScene, render_ortho_tile_rgb
from arena_assets.impl.splat_segment.cameras import FloorElevationGrid, estimate_floor_elevation_grid, plan_medial_cameras
from arena_assets.impl.splat_segment.grounding import GroundedSemantics, parse_vlm_grounding_json
from arena_assets.impl.splat_segment.lifting import ClusterConfig, MaskObservation2D, SegmentedObject3D, fuse_multiview_clusters, lift_view_masks
from arena_assets.impl.splat_segment.models import DEFAULT_DETECTOR, DEFAULT_EMBEDDER, DEFAULT_SEGMENTER, DetectionModels, load_detection_models
from arena_assets.impl.splat_segment.pipeline import (
    SplatSegmentConfig,
    SplatSegmentSummary,
    _build_map_free_probe,
    _parse_pose_dict_or_seq,
    ground_and_carve_candidates,
    run_splat_world_pipeline,
)
from arena_assets.impl.splat_segment.scan import (
    Raster,
    ScanLevel,
    collider_points_world,
    erode_square,
    find_scan_object,
    floor_mask,
    load_scan_gaussians,
    model_name_of,
    pose_matrix,
    read_scan_level,
    segment_distances,
    zones_mask,
)
from arena_assets.impl.splat_segment.tactile import TactileConfig, extract_tactile_polylines
from arena_assets.impl.splat_segment.vlm import (
    DEFAULT_VLM,
    PRIOR_PROMPTS,
    CandidateFacts,
    OpenAiChatVlm,
    parse_reply,
    prompt_sha256,
    reconcile,
    reject_reason,
    system_prompt,
    user_prompt,
)

if TYPE_CHECKING:
    import torch

DEFAULT_CLASSES = (
    "bench . chair . seat . table . desk . sofa . trash bin . recycling bin . waste bin . "
    "water dispenser . drinking fountain . vending machine . kiosk . information kiosk . "
    "sign stand . signboard . poster stand . bulletin board . notice board . wayfinding sign . "
    "potted plant . planter . reception desk . counter . locker . parcel locker . cabinet . "
    "fire extinguisher . stanchion . barrier . cart . display stand ."
)
"""Grounding DINO class phrases: facility furniture and fixtures people walk around, sit on, or queue at."""
_BACKGROUND_LABELS = frozenset({"", "floor", "ceiling", "wall", "room", "corridor", "hallway"})
_TACTILE_POS = (
    "overhead close-up view of a metallic stainless steel tactile paving guidance strip with four parallel raised ribs on a stone tile floor",
    "top-down floor close-up of a narrow ribbed tactile guidance tile for visually impaired pedestrians",
)
_TACTILE_NEG = (
    "overhead close-up view of plain flat smooth stone floor tiles without raised metallic ribs",
    "overhead close-up view of a painted floor arrow sticker, text decal, or colored floor tape",
    "overhead close-up view of a wall base, glass partition frame, or dark metal floor drain grate",
)
_OUTLINE_RGB = (40, 255, 90)
WORK_FORMAT = "arena-assets-splat-detect/1"


def v4_cluster_config() -> ClusterConfig:
    """Multi-view fusion thresholds of the validated ``smu_link_full_v4`` run."""
    return ClusterConfig(min_accum_weight=0.16, min_gaussians=60, min_core_gaussians=55, min_ceiling_column_gaussians=120, min_ceiling_mid_gaussians=180)


@dataclass(frozen=True)
class DetectConfig:
    """Everything that changes what detection finds; defaults are the values of the validated v4 run."""

    level_index: int = 0
    scan_object: str | None = None
    device: str | None = None
    detector: str = DEFAULT_DETECTOR
    segmenter: str = DEFAULT_SEGMENTER
    embedder: str = DEFAULT_EMBEDDER
    vlm_model: str = DEFAULT_VLM
    classes: str = DEFAULT_CLASSES
    tactile: bool = True
    floor_cell_m: float = 0.5
    floor_quantile: float = 0.08
    ortho_res_m: float = 0.02
    floor_slab_m: tuple[float, float] = (-0.10, 0.22)
    tactile_wall_clearance_m: float = 0.24
    tactile_flight_clearance_m: float = 0.15
    tactile_edge_erode_m: float = 0.24
    camera_spacing_m: float = 4.2
    camera_wall_clearance_m: float = 0.85
    camera_flight_clearance_m: float = 0.5
    eye_height_m: float = 1.30
    pitch_deg: float = -8.0
    image_size: int = 768
    fov_deg: float = 80.0
    max_depth_m: float = 18.0
    min_valid_depth_share: float = 0.22
    min_median_depth_m: float = 0.95
    min_box_px: float = 18.0
    max_box_share: float = 0.48
    nms_iou: float = 0.60
    min_mask_px: int = 160
    max_object_depth_m: float = 14.5
    depth_gate_m: tuple[float, float] = (0.65, 0.90)
    min_gated_px: int = 140
    lift_min_weight: float = 0.06
    lift_min_share: float = 0.30
    lift_min_gaussians: int = 35
    lift_min_core_gaussians: int = 30
    cluster: ClusterConfig = field(default_factory=v4_cluster_config)
    floor_containment_m: float = 0.35
    max_views_per_candidate: int = 3

    def fingerprint(self) -> str:
        """Digest of the detection settings that cached candidates depend on (not the VLM)."""
        doc = {k: v for k, v in asdict(self).items() if k not in ("vlm_model", "device")}
        doc["cluster"] = attrs.asdict(self.cluster)
        return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class StageStats:
    seconds: float = 0.0
    peak_gpu_mb: float = 0.0
    cached: bool = False


@dataclass
class DetectSummary:
    """What a detect run produced, per stage timings and peak GPU memory, for the report."""

    world_dir: Path
    work_dir: Path
    scan_object: str
    gaussians: int = 0
    cameras: int = 0
    views_kept: int = 0
    masks_lifted: int = 0
    candidates: int = 0
    carved: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    tactile_paths: int = 0
    tactile_length_m: float = 0.0
    stages: dict[str, StageStats] = field(default_factory=dict)
    post: SplatSegmentSummary | None = None
    device: str = ""
    gpu_name: str = ""
    gpu_total_mb: float = 0.0
    models: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["world_dir"] = str(self.world_dir)
        doc["work_dir"] = str(self.work_dir)
        if self.post is not None:
            doc["post"] = {**asdict(self.post), "world_dir": str(self.post.world_dir)}
        return doc


class _Stage:
    """Time a stage and record the peak GPU memory torch allocated in it."""

    def __init__(self, summary: DetectSummary, name: str, log: Callable[[str], None]) -> None:
        self._summary = summary
        self._name = name
        self._log = log
        self.stats = StageStats()

    def __enter__(self) -> StageStats:
        self._t0 = time.perf_counter()
        _cuda_reset_peak()
        return self.stats

    def __exit__(self, *exc: object) -> None:
        self.stats.seconds = round(time.perf_counter() - self._t0, 2)
        self.stats.peak_gpu_mb = _cuda_peak_mb()
        self._summary.stages[self._name] = self.stats
        note = " (cached)" if self.stats.cached else ""
        self._log(f"  {self._name}: {self.stats.seconds:.1f} s, peak GPU {self.stats.peak_gpu_mb:.0f} MB{note}")


def _cuda_reset_peak() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _cuda_peak_mb() -> float:
    try:
        import torch
    except ImportError:
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else 0.0


def _gpu_info(device: str) -> tuple[str, float]:
    try:
        import torch
    except ImportError:
        return "", 0.0
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return "", 0.0
    props = torch.cuda.get_device_properties(torch.device(device))
    return str(props.name), round(props.total_memory / 2**20, 1)


@dataclass
class _ViewCrops:
    """JPEG crops of one lifted observation, kept compressed until a candidate picks them."""

    spot_idx: int
    score: float
    n_gaussians: int
    outlined_jpeg: bytes


def _jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _unjpeg(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy non-maximum suppression, best score first."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= iou_thr]
    return keep


def _outline(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``rgb`` with a 2 px outline around ``mask``."""
    inner = erode_square(mask, 1)
    outer = ~erode_square(~mask, 1)
    out = rgb.copy()
    out[outer & ~inner] = _OUTLINE_RGB
    return out


def _pad_box(ys: np.ndarray, xs: np.ndarray, pad: int, h: int, w: int) -> tuple[int, int, int, int]:
    return max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1), max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)


class ScanDetector:
    """Run the detection stages for one scan bundle into ``work_dir`` and assemble the world at ``out_world``."""

    def __init__(
        self,
        scan_dir: Path,
        out_world: Path,
        work_dir: Path,
        config: DetectConfig,
        *,
        vlm: OpenAiChatVlm | None,
        models_factory: Callable[[DetectConfig, str], DetectionModels] | None = None,
        resume: bool = False,
        post_config: SplatSegmentConfig | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.scan_dir = scan_dir.resolve()
        self.out_world = out_world.resolve()
        self.work_dir = work_dir.resolve()
        self.cfg = config
        self.vlm = vlm
        self.resume = resume
        self.post_config = post_config
        self.log = log
        self._models_factory = models_factory or (lambda cfg, dev: load_detection_models(detector=cfg.detector, segmenter=cfg.segmenter, embedder=cfg.embedder, device=dev))
        self._models: DetectionModels | None = None
        _check_dirs(self.scan_dir, self.out_world, self.work_dir)

        self.world_doc: dict[str, Any] = yaml.safe_load((self.scan_dir / "world.yaml").read_text(encoding="utf-8"))
        self.level: ScanLevel = read_scan_level(self.world_doc, config.level_index)
        self.assets_root = self.scan_dir / "assets" / "Common" / "Object"
        self.scan_entry = find_scan_object(self.level, self.assets_root, config.scan_object)
        self.scan_model = model_name_of(self.scan_entry)
        self.scan_bundle = self.assets_root / self.scan_model
        self.world_T_scan = pose_matrix(_parse_pose_dict_or_seq(self.scan_entry.get("pose")))
        self.device = config.device or _default_device()
        gpu_name, gpu_mb = _gpu_info(self.device)
        self.summary = DetectSummary(world_dir=self.out_world, work_dir=self.work_dir, scan_object=str(self.scan_entry.get("name", "")), device=self.device, gpu_name=gpu_name, gpu_total_mb=gpu_mb)
        self.summary.models = {"detector": config.detector, "segmenter": config.segmenter, "embedder": config.embedder, "vlm": config.vlm_model}

    # -- work directory ---------------------------------------------------------------------------------------------

    def _manifest(self) -> dict[str, Any]:
        stamp = [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(self.scan_bundle.iterdir()) if p.is_file()]
        return {
            "format": WORK_FORMAT,
            "scan": str(self.scan_dir),
            "scan_object": self.summary.scan_object,
            "world_yaml_sha256": hashlib.sha256((self.scan_dir / "world.yaml").read_bytes()).hexdigest()[:16],
            "bundle_files": stamp,
            "detect_config": self.cfg.fingerprint(),
        }

    def _prepare_work_dir(self) -> None:
        manifest_path = self.work_dir / "manifest.json"
        manifest = self._manifest()
        if self.resume and manifest_path.is_file():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old != manifest:
                raise ValueError(f"{self.work_dir} holds stages of another scan or detection config; run without --resume to redo them")
        elif not self.resume and self.work_dir.exists():
            for item in self.work_dir.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def _cached(self, *names: str) -> bool:
        return self.resume and all((self.work_dir / n).exists() for n in names)

    def _models_loaded(self) -> DetectionModels:
        if self._models is None:
            self.log(f"loading {self.cfg.detector}, {self.cfg.segmenter}, {self.cfg.embedder} on {self.device}")
            self._models = self._models_factory(self.cfg, self.device)
        return self._models

    def _release_models(self) -> None:
        if self._models is not None:
            self._models.close()
            self._models = None

    # -- stages -----------------------------------------------------------------------------------------------------

    def run(self, *, candidates_only: bool = False) -> DetectSummary:
        """All stages, then the world; the summary also lands in ``<work_dir>/report.json``.

        ``candidates_only`` stops before grounding, so a GPU too small for the 2D models and the VLM together can run
        them one after the other: this, then the VLM server, then a ``resume`` run.
        """
        self._prepare_work_dir()
        self.log(f"scan {self.scan_dir} (object {self.summary.scan_object!r}), work dir {self.work_dir}")
        with _Stage(self.summary, "load", self.log):
            gaussians = load_scan_gaussians(self.scan_bundle, self.scan_model, self.world_T_scan)
        self.summary.gaussians = len(gaussians)
        self.log(f"  {len(gaussians):,} Gaussians")
        grid = self.floor_stage(gaussians)
        floor_z = grid.lookup(gaussians.means[:, :2]).astype(np.float32)
        ortho, alpha, raster = self.ortho_stage(gaussians, floor_z)
        if self.cfg.tactile:
            tactile = self.tactile_stage(ortho, alpha, raster)
        else:
            tactile = []
        candidates, crops, priors = self.candidates_stage(gaussians, floor_z, grid, ortho, raster)
        del gaussians, floor_z
        self._release_models()
        if not candidates_only:
            self.world_stage(candidates, crops, priors, tactile)
        (self.work_dir / "report.json").write_text(json.dumps(self.summary.to_json(), indent=2, default=str), encoding="utf-8")
        return self.summary

    def floor_stage(self, gaussians: GaussianSet) -> FloorElevationGrid:
        path = self.work_dir / "floor.npz"
        with _Stage(self.summary, "floor", self.log) as st:
            if self._cached("floor.npz"):
                st.cached = True
                doc = np.load(path)
                return FloorElevationGrid(z_grid=doc["z_grid"], walk_mask=doc["walk_mask"], x0=float(doc["x0"]), y0=float(doc["y0"]), cell_m=float(doc["cell_m"]))
            pts = collider_points_world(self.scan_bundle, self.scan_model, self.world_T_scan)
            if pts is None or len(pts) == 0:
                pts = gaussians.means[gaussians.opacities >= 0.25]
            grid = estimate_floor_elevation_grid(pts, self.level.bounds(), cell_m=self.cfg.floor_cell_m, floor_quantile=self.cfg.floor_quantile)
            np.savez_compressed(path, z_grid=grid.z_grid, walk_mask=grid.walk_mask, x0=grid.x0, y0=grid.y0, cell_m=grid.cell_m)
            return grid

    def ortho_stage(self, gaussians: GaussianSet, floor_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, Raster]:
        raster = Raster.covering(self.level.bounds(), self.cfg.ortho_res_m)
        rgb_path, alpha_path = self.work_dir / "ortho_rgb.png", self.work_dir / "ortho_alpha.png"
        Image.MAX_IMAGE_PIXELS = None
        with _Stage(self.summary, "ortho", self.log) as st:
            if self._cached("ortho_rgb.png", "ortho_alpha.png"):
                st.cached = True
                return np.asarray(Image.open(rgb_path).convert("RGB")), np.asarray(Image.open(alpha_path).convert("L")), raster
            rel = gaussians.means[:, 2] - floor_z
            lo, hi = self.cfg.floor_slab_m
            slab = gaussians.subset((rel >= lo) & (rel <= hi) & (gaussians.opacities >= 0.05))
            self.log(f"  floor slab: {len(slab):,} Gaussians, orthomosaic {raster.width} x {raster.height} px")
            means, covs, opac, rgbs = _as_tensors(slab, self.device)
            ortho = np.zeros((raster.height, raster.width, 3), dtype=np.uint8)
            alpha = np.zeros((raster.height, raster.width), dtype=np.uint8)
            tile_m = 32.0
            tile_px = int(round(tile_m / raster.res))
            for r0 in range(0, raster.height, tile_px):
                for c0 in range(0, raster.width, tile_px):
                    r1, c1 = min(raster.height, r0 + tile_px), min(raster.width, c0 + tile_px)
                    tx0, tx1 = raster.x0 + c0 * raster.res, raster.x0 + c1 * raster.res
                    ty1, ty0 = raster.y_top - r0 * raster.res, raster.y_top - r1 * raster.res
                    rgb_t, a_t = render_ortho_tile_rgb(means, covs, opac, rgbs, tx0, tx1, ty0, ty1, pixel_m=raster.res)
                    ortho[r0:r1, c0:c1] = np.clip(rgb_t[: r1 - r0, : c1 - c0] * 255.0, 0, 255).astype(np.uint8)
                    alpha[r0:r1, c0:c1] = np.clip(a_t[: r1 - r0, : c1 - c0] * 255.0, 0, 255).astype(np.uint8)
            del means, covs, opac, rgbs
            Image.fromarray(ortho).save(rgb_path, compress_level=1)
            Image.fromarray(alpha).save(alpha_path, compress_level=1)
            (self.work_dir / "ortho.json").write_text(json.dumps({"x0": raster.x0, "y_top": raster.y_top, "res_m": raster.res, "width": raster.width, "height": raster.height}), encoding="utf-8")
            return ortho, alpha, raster

    def tactile_stage(self, ortho: np.ndarray, alpha: np.ndarray, raster: Raster) -> list[dict[str, Any]]:
        path = self.work_dir / "tactile.json"
        with _Stage(self.summary, "tactile", self.log) as st:
            if self._cached("tactile.json"):
                st.cached = True
                paths = json.loads(path.read_text(encoding="utf-8"))["tactile_paths"]
            else:
                valid = floor_mask(self.level, raster, wall_clearance_m=self.cfg.tactile_wall_clearance_m, flight_clearance_m=self.cfg.tactile_flight_clearance_m, excluded_flight=lambda fl: fl.steep)
                valid &= erode_square(alpha > 140, int(round(self.cfg.tactile_edge_erode_m / raster.res)))
                self.log(f"  walkable floor {valid.sum() * raster.res**2:.0f} m^2")
                embedder = self._models_loaded().embedder
                prompts = (*_TACTILE_POS, *_TACTILE_NEG)

                def scorer(rgb: np.ndarray, pts: Sequence[tuple[float, float]]) -> float:
                    crops = _strip_crops(rgb, pts, raster)
                    if not crops:
                        return 0.5
                    probs = embedder.text_probs(crops, prompts)
                    return float(probs[:, : len(_TACTILE_POS)].sum(axis=1).mean())

                lines = extract_tactile_polylines(
                    ortho,
                    valid,
                    x_min=raster.x0,
                    y_max=raster.y_top,
                    config=TactileConfig(pixel_m=raster.res),
                    wall_segments=self.level.wall_segments(),
                    semantic_scorer=scorer,
                    device=self.device,
                )
                paths = [{"name": pl.name, "path": [list(p) for p in pl.path], "width": pl.width, "length_m": pl.length_m, "mean_rib_score": pl.mean_rib_score, "semantic_prob": pl.semantic_prob} for pl in lines]
                path.write_text(json.dumps({"tactile_paths": paths}, indent=1), encoding="utf-8")
        self.summary.tactile_paths = len(paths)
        self.summary.tactile_length_m = round(sum(float(p["length_m"]) for p in paths), 2)
        self.log(f"  {len(paths)} tactile strips, {self.summary.tactile_length_m} m")
        return paths

    def candidates_stage(self, gaussians: GaussianSet, floor_z: np.ndarray, grid: FloorElevationGrid, ortho: np.ndarray, raster: Raster) -> tuple[list[SegmentedObject3D], dict[str, list[np.ndarray]], dict[str, dict[str, float]]]:
        names = ("candidates.json", "candidates_gaussians.npz")
        with _Stage(self.summary, "candidates", self.log) as st:
            if self._cached(*names):
                st.cached = True
                return self._load_candidates()
            cams = self._cameras(grid)
            observations, crops, total_vis = self._detect_views(gaussians, floor_z, cams)
            cands = fuse_multiview_clusters(gaussians, total_vis, observations, floor_z_per_gaussian=floor_z, config=self.cfg.cluster)
            self.log(f"  {len(cands)} fused 3D candidates")
            cands = self._filter_candidates(cands)
            cands.sort(key=lambda c: (c.cy, c.cx))
            picked = {c.cand_id: self._pick_crops(c, observations, crops, ortho, raster) for c in cands}
            embedder = self._models_loaded().embedder
            prompts = [p for _, p in PRIOR_PROMPTS]
            priors: dict[str, dict[str, float]] = {}
            for c in cands:
                persp = picked[c.cand_id][0]
                probs = embedder.text_probs([_brighten(im) for im in persp], prompts).mean(axis=0) if persp else np.zeros(len(prompts))
                priors[c.cand_id] = {name: round(float(p), 4) for (name, _), p in zip(PRIOR_PROMPTS, probs, strict=True)}
            crop_lists = {cid: [*persp, *top][: self.cfg.max_views_per_candidate] for cid, (persp, top) in picked.items()}
            self._save_candidates(cands, crop_lists, priors)
            return cands, crop_lists, priors

    # -- candidates helpers -----------------------------------------------------------------------------------------

    def _cameras(self, grid: FloorElevationGrid) -> list[Any]:
        fine = Raster.covering(self.level.bounds(), 0.1)

        def walk(clearance: float) -> np.ndarray:
            mask = floor_mask(self.level, fine, wall_clearance_m=clearance, flight_clearance_m=self.cfg.camera_flight_clearance_m, excluded_flight=lambda fl: fl.kind != "ramp")
            ny, nx = grid.z_grid.shape
            xs = grid.x0 + (np.arange(nx) + 0.5) * grid.cell_m
            ys = grid.y0 + (np.arange(ny) + 0.5) * grid.cell_m
            gx, gy = np.meshgrid(xs, ys)
            return fine.sample(mask, gx, gy)

        walkable = walk(self.cfg.camera_wall_clearance_m)
        if not walkable.any():
            walkable = walk(0.45)
        cams = plan_medial_cameras(walkable, grid.x0, grid.y0, grid.cell_m, grid, spacing_m=self.cfg.camera_spacing_m, eye_height_m=self.cfg.eye_height_m, pitch_deg=self.cfg.pitch_deg, image_size=self.cfg.image_size, fov_deg=self.cfg.fov_deg)
        self.summary.cameras = len(cams)
        self.log(f"  {len(cams)} virtual cameras at {len({c.spot_idx for c in cams})} spots")
        return cams

    def _detect_views(self, gaussians: GaussianSet, floor_z: np.ndarray, cams: Sequence[Any]) -> tuple[list[MaskObservation2D], list[_ViewCrops], np.ndarray]:
        cfg = self.cfg
        models = self._models_loaded()
        scene = GpuGaussianScene(gaussians, dev=_torch_device(self.device))
        total_vis = np.zeros(len(gaussians), dtype=np.float32)
        observations: list[MaskObservation2D] = []
        crops: list[_ViewCrops] = []
        size = cfg.image_size
        empty = np.zeros((1, size, size), dtype=np.float32)
        t0 = time.perf_counter()
        for v_idx, pc in enumerate(cams):
            view = scene.render_rgbd_id(pc.camera, max_depth=cfg.max_depth_m)
            med = view.median
            valid_d = (med >= 0.85) & (med <= cfg.max_depth_m - 1.5)
            if float(valid_d.mean()) < cfg.min_valid_depth_share or (np.any(med > 0) and float(np.median(med[med > 0])) < cfg.min_median_depth_m):
                continue
            self.summary.views_kept += 1
            rgb = np.clip(view.rgb * 255.0, 0, 255).astype(np.uint8)
            masks, meta = self._view_masks(models, rgb, med)
            if masks:
                emb = models.embedder.image_features([m[3] for m in meta])
                obs, vis = lift_view_masks(
                    scene,
                    gaussians,
                    pc.camera,
                    np.stack(masks).astype(np.float32),
                    [m[1] for m in meta],
                    [m[0] for m in meta],
                    emb,
                    view_id=pc.cam_id,
                    spot_idx=pc.spot_idx,
                    floor_z_per_gaussian=floor_z,
                    max_depth=cfg.max_depth_m,
                    min_weight=cfg.lift_min_weight,
                    min_visibility_share=cfg.lift_min_share,
                    min_gaussians=cfg.lift_min_gaussians,
                    min_core_gaussians=cfg.lift_min_core_gaussians,
                )
                for o in obs:
                    observations.append(o)
                    crops.append(_ViewCrops(spot_idx=pc.spot_idx, score=o.score, n_gaussians=len(o.gaussian_ids), outlined_jpeg=meta[o.mask_index][2]))
            else:
                _, vis = scene.lift_2d_masks_np(pc.camera, empty, max_depth=cfg.max_depth_m)
            total_vis += vis
            if (v_idx + 1) % 40 == 0 or v_idx + 1 == len(cams):
                self.log(f"  view {v_idx + 1}/{len(cams)}: kept {self.summary.views_kept}, lifted masks {len(observations)}, {time.perf_counter() - t0:.0f} s")
        self.summary.masks_lifted = len(observations)
        del scene
        return observations, crops, total_vis

    def _view_masks(self, models: DetectionModels, rgb: np.ndarray, med: np.ndarray) -> tuple[list[np.ndarray], list[tuple[float, str, bytes, np.ndarray]]]:
        """Depth-gated masks of one view and per mask ``(score, label, outlined crop JPEG, raw crop)``."""
        cfg = self.cfg
        h, w = rgb.shape[:2]
        det = models.detector(rgb, cfg.classes)
        keep = []
        for i, (bx0, by0, bx1, by1) in enumerate(det.boxes):
            bw, bh = bx1 - bx0, by1 - by0
            if bw < cfg.min_box_px or bh < cfg.min_box_px or bw * bh / float(h * w) > cfg.max_box_share or det.labels[i].lower() in _BACKGROUND_LABELS:
                continue
            keep.append(i)
        if not keep:
            return [], []
        boxes, scores = det.boxes[keep], det.scores[keep]
        labels = [det.labels[i] for i in keep]
        order = nms_xyxy(boxes, scores, cfg.nms_iou)
        boxes, scores, labels = boxes[order], scores[order], [labels[i] for i in order]
        raw_masks = models.segmenter(rgb, boxes)
        masks: list[np.ndarray] = []
        meta: list[tuple[float, str, bytes, np.ndarray]] = []
        near, far = cfg.depth_gate_m
        for mi in range(len(boxes)):
            m2d = raw_masks[mi]
            if int(m2d.sum()) < cfg.min_mask_px:
                continue
            depths = med[m2d & (med > 0.4)]
            if len(depths) < 80:
                continue
            fg = float(np.percentile(depths, 35))
            if fg > cfg.max_object_depth_m:
                continue
            gated = m2d & (med > max(0.35, fg - near)) & (med <= fg + far)
            if int(gated.sum()) < cfg.min_gated_px:
                continue
            ys, xs = np.nonzero(gated)
            r0, r1, c0, c1 = _pad_box(ys, xs, 24, h, w)
            raw = rgb[r0:r1, c0:c1]
            r0, r1, c0, c1 = _pad_box(ys, xs, 70, h, w)
            outlined = _outline(rgb, gated)[r0:r1, c0:c1]
            masks.append(gated)
            meta.append((float(scores[mi]), labels[mi], _jpeg(outlined), raw))
        return masks, meta

    def _filter_candidates(self, cands: list[SegmentedObject3D]) -> list[SegmentedObject3D]:
        """Drop candidates centred outside the zones (grown by ``floor_containment_m``) and thin, tall, long wall slices."""
        fine = Raster.covering(self.level.bounds(), 0.1)
        inside = zones_mask(self.level, fine, self.cfg.floor_containment_m) if self.level.zones else None
        out = []
        for c in cands:
            if inside is not None and not bool(fine.sample(inside, np.array([c.cx]), np.array([c.cy]))[0]):
                continue
            if max(c.width, c.depth) > 3.2 and min(c.width, c.depth) < 0.14 and c.height > 2.15:
                continue
            out.append(c)
        if len(out) != len(cands):
            self.log(f"  {len(cands) - len(out)} candidates off the floor or wall slices dropped")
        self.summary.candidates = len(out)
        return out

    def _pick_crops(self, cand: SegmentedObject3D, observations: Sequence[MaskObservation2D], crops: Sequence[_ViewCrops], ortho: np.ndarray, raster: Raster) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Up to three views (two may share a camera spot, then one per spot), best score times log size first, and a top-down patch."""
        members = sorted(cand.member_ids, key=lambda m: crops[m].score * math.log1p(crops[m].n_gaussians), reverse=True)
        picked: list[int] = []
        spots: set[int] = set()
        for m in members:
            if crops[m].spot_idx not in spots or len(picked) < 2:
                picked.append(m)
                spots.add(crops[m].spot_idx)
            if len(picked) == 3:
                break
        persp = [_unjpeg(crops[m].outlined_jpeg) for m in picked]
        top = _topdown_patch(cand, ortho, raster)
        return persp, ([top] if top is not None else [])

    def _save_candidates(self, cands: Sequence[SegmentedObject3D], crops: dict[str, list[np.ndarray]], priors: dict[str, dict[str, float]]) -> None:
        cdir = self.work_dir / "candidates"
        if cdir.exists():
            shutil.rmtree(cdir)
        rows = []
        for c in cands:
            sub = cdir / c.cand_id
            sub.mkdir(parents=True)
            for k, im in enumerate(crops[c.cand_id]):
                Image.fromarray(im).save(sub / f"view_{k}.png")
            row = {k: v for k, v in attrs.asdict(c).items() if k != "gaussian_ids"}
            row["member_ids"] = list(c.member_ids)
            row["num_gaussians"] = len(c.gaussian_ids)
            row["views"] = len(crops[c.cand_id])
            row["priors"] = priors[c.cand_id]
            row["dist_long_wall_m"] = self._dist_long_wall(c)
            rows.append(row)
        np.savez_compressed(self.work_dir / "candidates_gaussians.npz", **{c.cand_id: c.gaussian_ids for c in cands})
        doc = {"cameras": self.summary.cameras, "views_kept": self.summary.views_kept, "masks_lifted": self.summary.masks_lifted, "candidates": rows}
        (self.work_dir / "candidates.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")

    def _load_candidates(self) -> tuple[list[SegmentedObject3D], dict[str, list[np.ndarray]], dict[str, dict[str, float]]]:
        doc = json.loads((self.work_dir / "candidates.json").read_text(encoding="utf-8"))
        ids = np.load(self.work_dir / "candidates_gaussians.npz")
        fields = {a.name for a in attrs.fields(SegmentedObject3D)}
        cands, crops, priors = [], {}, {}
        for row in doc["candidates"]:
            kw = {k: v for k, v in row.items() if k in fields}
            kw["gaussian_ids"] = ids[row["cand_id"]]
            kw["member_ids"] = tuple(row.get("member_ids") or ())
            cands.append(SegmentedObject3D(**kw))
            sub = self.work_dir / "candidates" / row["cand_id"]
            crops[row["cand_id"]] = [np.asarray(Image.open(sub / f"view_{k}.png").convert("RGB")) for k in range(int(row["views"]))]
            priors[row["cand_id"]] = dict(row["priors"])
        self.summary.cameras = int(doc.get("cameras", 0))
        self.summary.views_kept = int(doc.get("views_kept", 0))
        self.summary.masks_lifted = int(doc.get("masks_lifted", 0))
        self.summary.candidates = len(cands)
        return cands, crops, priors

    def _dist_long_wall(self, cand: SegmentedObject3D) -> float:
        d = float(segment_distances(np.array([[cand.cx, cand.cy]]), self.level.long_wall_segments())[0])
        return round(d, 3) if math.isfinite(d) else 99.0

    # -- grounding and world ----------------------------------------------------------------------------------------

    def _ground_fn(self, priors: dict[str, dict[str, float]]) -> Callable[[SegmentedObject3D, Sequence[np.ndarray]], GroundedSemantics]:
        audit_path = self.work_dir / "grounding.json"
        audit: dict[str, dict[str, Any]] = json.loads(audit_path.read_text(encoding="utf-8")) if self.resume and audit_path.is_file() else {}
        system = system_prompt()
        vlm = self.vlm
        if vlm is None:
            raise ValueError("grounding needs a VLM endpoint")

        def ground(cand: SegmentedObject3D, images: Sequence[np.ndarray]) -> GroundedSemantics:
            facts = CandidateFacts(num_gaussians=len(cand.gaussian_ids), dist_long_wall_m=self._dist_long_wall(cand), priors=priors.get(cand.cand_id, {}))
            user = user_prompt(cand, facts)
            sha = prompt_sha256(system, user)
            rec = audit.get(cand.cand_id)
            if rec is None or rec.get("prompt_sha") != sha or rec.get("model") != vlm.model:
                raw = vlm.complete(system, user, images)
                rec = {"cand_id": cand.cand_id, "model": vlm.model, "prompt_sha": sha, "reply": raw}
            payload = reconcile(parse_reply(str(rec["reply"])), cand, facts.priors)
            reason = reject_reason(payload, cand)
            sem = GroundedSemantics(is_discrete_object=False, label="background", desc="", asa_kind="structure") if reason else parse_vlm_grounding_json(json.dumps(payload), cand)
            if not reason and not sem.is_discrete_object:
                reason = "floor_to_ceiling_structural_column" if sem.label == "structural_column" else "vlm_background_or_structure"
            rec.update({"payload": payload, "priors_top3": facts.top3(), "accepted": not reason, "reject_reason": reason, "label": sem.label, "asa_kind": sem.asa_kind, "cx": cand.cx, "cy": cand.cy, "w": cand.width, "d": cand.depth, "h": cand.height})
            audit[cand.cand_id] = rec
            audit_path.write_text(json.dumps(audit, indent=1), encoding="utf-8")
            if reason:
                self.summary.rejected.append({"cand_id": cand.cand_id, "reason": reason, "label": str(payload.get("label", cand.label)), "cx": cand.cx, "cy": cand.cy})
            return sem

        return ground

    def world_stage(self, candidates: list[SegmentedObject3D], crops: dict[str, list[np.ndarray]], priors: dict[str, dict[str, float]], tactile: list[dict[str, Any]]) -> None:
        with _Stage(self.summary, "grounding_and_carving", self.log):
            _stage_world(self.scan_dir, self.out_world)
            assets_out = self.out_world / "assets" / "Common" / "Object"
            source = _splat_source(self.scan_bundle, self.scan_model)
            col = self.scan_bundle / f"{self.scan_model}.collider.obj"
            carved = ground_and_carve_candidates(
                candidates,
                source,
                assets_out,
                self._ground_fn(priors),
                walls=self.level.walls,
                is_free_fn=_build_map_free_probe(self.out_world),
                source_collider_mesh=col if col.is_file() else None,
                world_T_source=self.world_T_scan,
                crops_fn=lambda c: crops.get(c.cand_id, []),
            )
            self.log(f"  {len(carved)} objects carved, {len(self.summary.rejected)} candidates rejected")
            preexisting = [str(o.get("name", "")) for o in self.level.objects]
            self._write_world(carved, tactile)
            self.summary.carved = [
                {"name": b.obj_name, "label": b.semantics.label, "asa_kind": b.semantics.asa_kind, "asa_mount": b.semantics.asa_mount, "tags": b.tags, "x": round(b.pose[0], 4), "y": round(b.pose[1], 4), "z": round(b.pose[2], 4), "yaw": round(b.pose[3], 4), "gaussians": b.kept_gaussians, "collider": b.collider_mode}
                for b in carved
            ]
        with _Stage(self.summary, "post", self.log):
            base = self.post_config or SplatSegmentConfig()
            post_cfg = SplatSegmentConfig(**{**asdict(base), "scan_object_name": self.summary.scan_object, "skip_object_names": tuple(preexisting), "dry_run": False})
            self.summary.post = run_splat_world_pipeline(self.out_world, config=post_cfg)

    def _write_world(self, carved: Sequence[Any], tactile: Sequence[dict[str, Any]]) -> None:
        wpath = self.out_world / "world.yaml"
        doc = yaml.safe_load(wpath.read_text(encoding="utf-8"))
        level = doc["levels"][self.cfg.level_index]
        objects = list(level.get("objects") or [])
        for b in carved:
            x, y, z, yaw = b.pose
            objects.append({"name": b.obj_name, "model": f"Common/Object/{b.model_name}", "pose": {"x": round(x, 4), "y": round(y, 4), "z": round(z, 4), "yaw": round(yaw, 4)}})
        level["objects"] = objects
        if tactile:
            level["tactile_paths"] = [{"name": t["name"], "path": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in t["path"]], "width": float(t["width"])} for t in tactile]
        wpath.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        kg_path = self.out_world / "kg.yaml"
        if kg_path.is_file() and carved:
            kg = yaml.safe_load(kg_path.read_text(encoding="utf-8")) or {}
            entities = list(kg.get("entities") or [])
            known = {e.get("id") for e in entities if isinstance(e, dict)}
            for b in carved:
                eid = f"obj:{b.obj_name}"
                if eid not in known:
                    entities.append({"id": eid, "props": {"label": b.semantics.desc}})
            kg["entities"] = entities
            kg_path.write_text(yaml.safe_dump(kg, sort_keys=False, width=120), encoding="utf-8")


def _default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _torch_device(device: str) -> torch.device | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.device(device)


def _as_tensors(g: GaussianSet, device: str) -> tuple[Any, Any, Any, Any]:
    rgbs = g.rgbs if g.rgbs is not None else np.full((len(g), 3), 0.5, dtype=np.float32)
    arrays = (g.means, g.covariances, g.opacities, rgbs)
    try:
        import torch
    except ImportError:
        return tuple(np.asarray(a, dtype=np.float32) for a in arrays)  # type: ignore[return-value]
    dev = torch.device(device)
    return tuple(torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev) for a in arrays)  # type: ignore[return-value]


def _brighten(rgb: np.ndarray) -> np.ndarray:
    from arena_assets.impl.splat_segment.grounding import auto_brighten_rgb

    return auto_brighten_rgb(rgb)


def _strip_crops(rgb: np.ndarray, pts: Sequence[tuple[float, float]], raster: Raster, half_px: int = 28) -> list[np.ndarray]:
    """56 x 56 px orthomosaic crops at up to five spots along a strip polyline."""
    seg = np.asarray(pts, dtype=np.float64)
    if len(seg) < 2:
        return []
    lens = np.hypot(*np.diff(seg, axis=0).T)
    total = float(lens.sum())
    n = min(5, max(1, int(total // 1.5) + 1))
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    h, w = rgb.shape[:2]
    out = []
    for d in np.linspace(min(0.35, total * 0.25), max(0.0, total - 0.35), n):
        k = int(np.clip(np.searchsorted(cum, d) - 1, 0, len(lens) - 1))
        t = (d - cum[k]) / max(lens[k], 1e-9)
        x, y = seg[k] + t * (seg[k + 1] - seg[k])
        col, row = raster.pixel(float(x), float(y))
        c0, c1, r0, r1 = max(0, col - half_px), min(w, col + half_px), max(0, row - half_px), min(h, row + half_px)
        if c1 - c0 >= 32 and r1 - r0 >= 32:
            out.append(rgb[r0:r1, c0:c1])
    return out


def _topdown_patch(cand: SegmentedObject3D, ortho: np.ndarray, raster: Raster, half_m: float = 1.8) -> np.ndarray | None:
    """A ``2 * half_m`` square of the orthomosaic around the candidate with its footprint outlined."""
    half = int(round(half_m / raster.res))
    col, row = raster.pixel(cand.cx, cand.cy)
    c0, c1 = max(0, col - half), min(ortho.shape[1], col + half)
    r0, r1 = max(0, row - half), min(ortho.shape[0], row + half)
    if c1 - c0 <= 20 or r1 - r0 <= 20:
        return None
    img = Image.fromarray(ortho[r0:r1, c0:c1].copy())
    ca, sa = math.cos(cand.yaw), math.sin(cand.yaw)
    corners = [(cand.cx + lx * ca - ly * sa, cand.cy + lx * sa + ly * ca) for lx, ly in ((-cand.width / 2, -cand.depth / 2), (cand.width / 2, -cand.depth / 2), (cand.width / 2, cand.depth / 2), (-cand.width / 2, cand.depth / 2))]
    px = [((x - raster.x0) / raster.res - c0, (raster.y_top - y) / raster.res - r0) for x, y in corners]
    ImageDraw.Draw(img).polygon(px, outline=_OUTLINE_RGB, width=2)
    return np.asarray(img)


def _splat_source(bundle: Path, model: str) -> Path:
    for ext in (".usda", ".usdc", ".usd", ".gaussians.usdc"):
        p = bundle / f"{model}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"{bundle} holds no {model}.usda splat wrapper")


def _check_dirs(scan_dir: Path, out_world: Path, work_dir: Path) -> None:
    if not (scan_dir / "world.yaml").is_file():
        raise FileNotFoundError(f"{scan_dir}/world.yaml does not exist")
    for a, b, what in ((out_world, scan_dir, "the output world"), (work_dir, scan_dir, "the work dir"), (work_dir, out_world, "the work dir")):
        if a == b or b in a.parents or a in b.parents:
            raise ValueError(f"{what} {a} must lie outside {b}")
    if out_world.exists() and any(out_world.iterdir()) and not (out_world / "world.yaml").is_file():
        raise ValueError(f"{out_world} exists and is not a world, refusing to replace it")


def _stage_world(scan_dir: Path, out_world: Path) -> None:
    """A plain copy of the scan bundle at ``out_world`` (no hardlinks: nothing done to the world may reach the scan)."""
    if out_world.exists():
        shutil.rmtree(out_world)
    shutil.copytree(scan_dir, out_world)
