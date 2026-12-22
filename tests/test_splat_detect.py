"""Unit tests for `arena-assets splat-segment --detect`: scan-bundle rasters, the local-endpoint guard, VLM reconciliation, and a whole synthetic scan run with stubbed models."""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import re
import shutil
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml
from pxr import Gf, Usd, UsdGeom, UsdVol, Vt

from arena_assets.impl import ANNOTATION_NAME
from arena_assets.impl.collider_gen import gaussians as cg_gaussians
from arena_assets.impl.splat_segment import SegmentedObject3D, parse_vlm_grounding_json
from arena_assets.impl.splat_segment.detect import DetectConfig, ScanDetector, nms_xyxy
from arena_assets.impl.splat_segment.lifting import ClusterConfig
from arena_assets.impl.splat_segment.models import DetectionModels, Detections
from arena_assets.impl.splat_segment.scan import Raster, erode_square, find_scan_object, read_scan_level, tactile_search_mask
from arena_assets.impl.splat_segment.vlm import PRIOR_PROMPTS, EndpointError, OpenAiChatVlm, is_local_host, parse_reply, reconcile, reject_reason, resolve_endpoint
from arena_assets.semantic.lint import lint_file
from arena_assets.semantic.taxonomy import load_spec

RED = (0.85, 0.22, 0.15)
BLUE = (0.15, 0.25, 0.85)
BEIGE = (0.76, 0.74, 0.68)


def _cand(**kw: object) -> SegmentedObject3D:
    base: dict[str, object] = {
        "cand_id": "cand_001",
        "num_views": 4,
        "num_masks": 4,
        "gaussian_ids": np.arange(100, dtype=np.int64),
        "label": "bench",
        "label_votes": {"bench": 3.0},
        "cx": 0.0,
        "cy": 0.0,
        "z_floor": 0.0,
        "z_min_rel": 0.02,
        "z_max_rel": 0.5,
        "width": 0.5,
        "depth": 1.4,
        "height": 0.48,
        "yaw": 0.0,
        "reaches_ceiling": False,
        "upper_column_gaussians": 0,
    }
    base.update(kw)
    return SegmentedObject3D(**base)  # type: ignore[arg-type]


# -- scan bundle -------------------------------------------------------------------------------------------------------


def _box_points(rng: np.random.Generator, center: tuple[float, float], size: tuple[float, float, float], n: int) -> np.ndarray:
    hx, hy, h = size[0] / 2, size[1] / 2, size[2]
    return np.column_stack([rng.uniform(center[0] - hx, center[0] + hx, n), rng.uniform(center[1] - hy, center[1] + hy, n), rng.uniform(0.06, h, n)])


def _write_scan_bundle(root: Path, model: str = "hall_scan") -> Path:
    """A 14 x 5 m hall scan: a beige floor, a red bench at (4, 3.9), a blue bin at (9, 1), walls round it, one stair at the east end."""
    bundle = root / "assets" / "Common" / "Object" / model
    bundle.mkdir(parents=True)
    rng = np.random.default_rng(7)
    fx, fy = np.meshgrid(np.arange(0.05, 14.0, 0.12), np.arange(0.05, 5.0, 0.12))
    floor = np.column_stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)])
    bench = _box_points(rng, (4.0, 3.9), (1.4, 0.5, 0.48), 500)
    ang = rng.uniform(0, 2 * math.pi, 400)
    rad = 0.25 * np.sqrt(rng.uniform(0, 1, 400))
    bin_pts = np.column_stack([9.0 + rad * np.cos(ang), 1.0 + rad * np.sin(ang), rng.uniform(0.06, 0.85, 400)])
    pts = np.vstack([floor, bench, bin_pts]).astype(np.float32)
    rgbs = np.vstack([np.tile(BEIGE, (len(floor), 1)), np.tile(RED, (len(bench), 1)), np.tile(BLUE, (len(bin_pts), 1))]).astype(np.float32)
    scales = np.vstack([np.tile((0.09, 0.09, 0.01), (len(floor), 1)), np.tile((0.06, 0.06, 0.06), (len(bench) + len(bin_pts), 1))]).astype(np.float32)

    stage = Usd.Stage.CreateNew(str(bundle / f"{model}.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, f"/{model}").GetPrim())
    prim = UsdVol.ParticleField3DGaussianSplat.Define(stage, f"/{model}/gaussians").GetPrim()
    n = len(pts)
    UsdVol.ParticleFieldPositionAttributeAPI.Apply(prim).CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    UsdVol.ParticleFieldOrientationAttributeAPI.Apply(prim).CreateOrientationsAttr(Vt.QuatfArray([Gf.Quatf(1.0, 0.0, 0.0, 0.0)] * n))
    UsdVol.ParticleFieldScaleAttributeAPI.Apply(prim).CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, s)) for s in scales]))
    UsdVol.ParticleFieldOpacityAttributeAPI.Apply(prim).CreateOpacitiesAttr(Vt.FloatArray([0.95] * n))
    sh = UsdVol.ParticleFieldSphericalHarmonicsAttributeAPI.Apply(prim)
    sh.CreateRadianceSphericalHarmonicsDegreeAttr(0)
    sh0 = (rgbs - 0.5) / cg_gaussians.SH_C0
    sh.CreateRadianceSphericalHarmonicsCoefficientsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, c)) for c in sh0]))
    stage.GetRootLayer().Save()
    (bundle / f"{model}.collider.obj").write_text("v 0 0 0\nv 14 0 0\nv 14 5 0\nv 0 5 0\nf 1 2 3\nf 1 3 4\n", encoding="utf-8")

    world = {
        "format": "arena-world/2",
        "levels": [
            {
                "id": "0",
                "zones": [{"name": "hall", "polygon": [[0, 0], [14, 0], [14, 5], [0, 5]]}],
                "walls": [{"path": [[0, 0], [14, 0], [14, 5], [0, 5]], "closed": True, "kind": "scan_boundary"}],
                "stairs": [{"name": "stair_up", "mouth": [13.0, 1.0], "mouth_side": "-y", "size": [2.0, 1.2], "rise": 1.5, "to": "0"}],
                "objects": [{"name": "hall_scan", "model": model, "pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}],
            }
        ],
    }
    (root / "world.yaml").write_text(yaml.safe_dump(world, sort_keys=False), encoding="utf-8")
    kind_dir = root / "assets" / "Common" / "Wall" / "scan_boundary"
    kind_dir.mkdir(parents=True)
    (kind_dir / "scan_boundary.yaml").write_text("main:\n- {material: Plaster_Wall, height: 2.5, visible: false, shadows: false, solid: false}\n", encoding="utf-8")
    (root / "kg.yaml").write_text("format: arena-kg/1\nuses: [core@2]\nentities:\n- id: room:hall\n  props: {type: Hall}\n", encoding="utf-8")
    return root


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def test_scan_level_rasters_and_scan_object(tmp_path: Path) -> None:
    pytest.importorskip("arena_simulation_setup")
    shapely = pytest.importorskip("shapely")
    pytest.importorskip("cv2")
    scan = _write_scan_bundle(tmp_path / "scan")
    doc = yaml.safe_load((scan / "world.yaml").read_text(encoding="utf-8"))
    level = read_scan_level(scan, doc)
    assert level.bounds() == (0.0, 0.0, 14.0, 5.0)
    assert len(level.wall_segments()) > 4  # the hall outline plus the stair sides Arena builds
    assert {fl.kind for fl in level.flights} == {"stairs"} and all(fl.steep for fl in level.flights)
    assert shapely.union_all([shapely.Polygon(fl.corners) for fl in level.flights]).equals(shapely.box(12.4, 1.0, 13.6, 3.0))

    walk = level.walkway(wall_clearance_m=0.85, flight_clearance_m=0.5)
    hit = lambda x, y: bool(shapely.contains_xy(walk, x, y))  # noqa: E731
    assert hit(5.0, 2.5)
    assert not hit(0.5, 2.5)  # inside the wall band
    assert not hit(13.0, 2.0)  # on the stair
    assert not hit(12.0, 2.0)  # in the stair's clearance band
    assert not hit(-0.5, 2.5)  # outside the zones
    grown = level.floor().buffer(0.35)
    assert bool(shapely.contains_xy(grown, -0.2, 2.5))
    assert not bool(shapely.contains_xy(grown, -0.6, 2.5))
    assert level.long_walls().distance(shapely.Point(7.0, 2.5)) == pytest.approx(2.5)

    raster = Raster.covering(level.bounds(), 0.02)
    alpha = np.full((raster.height, raster.width), 255, dtype=np.uint8)
    search = tactile_search_mask(level, raster, alpha)
    at = lambda x, y: bool(search[raster.pixel(x, y)[1], raster.pixel(x, y)[0]])  # noqa: E731
    assert at(5.0, 2.5)
    assert not at(0.1, 2.5)  # within 0.24 m of the wall
    assert not at(13.0, 2.0)  # on the stair
    assert not at(-0.5, 2.5)  # outside the zones
    alpha[:, : raster.width // 2] = 0
    assert not tactile_search_mask(level, raster, alpha)[raster.pixel(5.0, 2.5)[1], raster.pixel(5.0, 2.5)[0]]

    entry = find_scan_object(level, scan / "assets" / "Common" / "Object")
    assert entry["name"] == "hall_scan"
    with pytest.raises(ValueError, match="no object named"):
        find_scan_object(level, scan / "assets" / "Common" / "Object", "link_scan")

    rng = np.random.default_rng(1)
    mask = rng.uniform(size=(40, 50)) > 0.2
    naive = np.ones_like(mask)
    pad = np.pad(mask, 2, mode="edge")
    for dy in range(5):
        for dx in range(5):
            naive &= pad[dy : dy + 40, dx : dx + 50]
    assert np.array_equal(erode_square(mask, 2), naive)

    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    assert nms_xyxy(boxes, np.array([0.9, 0.8, 0.7]), 0.6) == [0, 2]


# -- endpoint guard and client -----------------------------------------------------------------------------------------


def test_vlm_endpoint_must_be_local() -> None:
    with pytest.raises(EndpointError, match="LLM_API_ENDPOINT is not set"):
        resolve_endpoint({})
    with pytest.raises(EndpointError, match="not on this machine"):
        resolve_endpoint({"LLM_API_ENDPOINT": "https://8.8.8.8/api"})
    with pytest.raises(EndpointError, match="not an http"):
        resolve_endpoint({"LLM_API_ENDPOINT": "localhost:4000"})
    assert resolve_endpoint({"LLM_API_ENDPOINT": "http://localhost:4000/"}) == "http://localhost:4000"
    assert resolve_endpoint({"LLM_API_ENDPOINT": "http://8.8.8.8:4000"}, allow_remote=True) == "http://8.8.8.8:4000"
    for host in ("127.0.0.1", "10.1.2.3", "192.168.0.7", "172.16.4.4", "::1", "[fe80::1]"):
        assert is_local_host(host), host
    for host in ("8.8.8.8", "1.1.1.1", "", "2606:4700::1111"):
        assert not is_local_host(host), host


class _ChatHandler(http.server.BaseHTTPRequestHandler):
    seen: list[dict[str, object]] = []
    as_reasoning = False

    def log_message(self, *args: object) -> None:
        pass

    def _reply(self, doc: dict[str, object]) -> None:
        body = json.dumps(doc).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._reply({"data": [{"id": "qwen"}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        text = '```json\n{"is_discrete_object": true, "label": "trash_bin", "asa_kind": "bin"}\n```'
        message = {"content": None, "reasoning_content": text} if type(self).as_reasoning else {"content": text}
        self._reply({"choices": [{"message": message}]})


@pytest.fixture
def chat_server() -> Iterator[str]:
    _ChatHandler.seen = []
    _ChatHandler.as_reasoning = False
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_openai_chat_client_sends_images_to_local_server(chat_server: str) -> None:
    with pytest.raises(EndpointError, match="serves \\['qwen'\\]"):
        OpenAiChatVlm(chat_server, "Qwen/Qwen2.5-VL-7B-Instruct").check()
    vlm = OpenAiChatVlm(chat_server, "qwen")
    vlm.check()
    reply = vlm.complete("system text", "user text", [np.full((64, 80, 3), 30, dtype=np.uint8)])
    assert parse_reply(reply) == {"is_discrete_object": True, "label": "trash_bin", "asa_kind": "bin"}
    (call,) = _ChatHandler.seen
    assert call["path"] == "/v1/chat/completions"
    assert call["auth"] == "Bearer sk-local"
    body = call["body"]
    assert isinstance(body, dict) and body["model"] == "qwen" and body["temperature"] == 0.0
    content = body["messages"][1]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[-1] == {"type": "text", "text": "user text"}

    # A server with a reasoning parser on a non-reasoning model answers in `reasoning_content`: an error, not "no object"
    _ChatHandler.as_reasoning = True
    with pytest.raises(EndpointError, match="without a reasoning parser"):
        vlm.complete("system text", "user text", [])


# -- reconciliation ----------------------------------------------------------------------------------------------------


def _priors(**probs: float) -> dict[str, float]:
    out = {name: 0.01 for name, _ in PRIOR_PROMPTS}
    out.update({k.replace("_", " "): v for k, v in probs.items()})
    return out


def test_vlm_answers_reconciled_with_priors_and_size() -> None:
    assert parse_reply("no json here") == {"is_discrete_object": False, "why_rejected": "invalid_json"}

    # (a) a dark multi-view object called background, SigLIP sure it is a plant -> kept
    rescued = reconcile({"is_discrete_object": False}, _cand(width=0.5, depth=0.5, height=1.1), _priors(potted_plant=0.7))
    assert rescued["is_discrete_object"] and rescued["asa_kind"] == "plant" and rescued["rescued_by_priors"] == "potted plant"
    assert not reconcile({"is_discrete_object": False}, _cand(num_views=2), _priors(potted_plant=0.7))["is_discrete_object"]
    assert not reconcile({"is_discrete_object": False}, _cand(), _priors(potted_plant=0.7, wall=0.3))["is_discrete_object"]

    # (b) a long low "plant" is a bench
    bench = reconcile({"is_discrete_object": True, "asa_kind": "plant", "label": "planter"}, _cand(width=0.5, depth=1.4, height=0.45), _priors())
    assert bench["asa_kind"] == "bench" and bench["label"] == "wooden_bench"

    # (d) dispenser/counter/sign split by words and priors
    kiosk = reconcile({"is_discrete_object": True, "asa_kind": "dispenser", "desc": "a self-service touchscreen payment terminal"}, _cand(width=0.6, depth=0.5, height=1.6), _priors())
    assert kiosk["asa_kind"] == "counter" and kiosk["label"] == "service_kiosk"
    vend = reconcile({"is_discrete_object": True, "asa_kind": "appliance", "desc": "a drink machine with bottles"}, _cand(width=0.9, depth=0.8, height=1.9), _priors())
    assert vend["asa_kind"] == "dispenser" and vend["label"] == "vending_machine"
    poster = reconcile({"is_discrete_object": True, "asa_kind": "sign", "asa_mount": "wall", "desc": "a printed poster"}, _cand(width=0.1, depth=1.0, height=1.5), _priors())
    assert poster["asa_kind"] == "sign" and poster["label"] == "wall_poster"

    assert reject_reason({"is_discrete_object": False}, _cand()) == "vlm_background_or_structure"
    assert reject_reason({"is_discrete_object": True, "asa_kind": "structure"}, _cand()) == "asa_kind_structure"
    assert reject_reason({"is_discrete_object": True, "asa_kind": "lamp", "asa_mount": "ceiling"}, _cand(z_min_rel=2.0)) == "ceiling_fixture"
    assert reject_reason({"is_discrete_object": True, "asa_kind": "bench"}, _cand()) == ""

    # A tall vending machine against a ceiling-reaching column stays an object; a wide pillar-like cabinet does not
    tall = _cand(width=0.8, depth=1.15, height=2.0, reaches_ceiling=True, upper_column_gaussians=300)
    assert parse_vlm_grounding_json('{"is_discrete_object": true, "label": "vending_machine", "asa_kind": "dispenser"}', tall).is_discrete_object
    assert not parse_vlm_grounding_json('{"is_discrete_object": true, "label": "cabinet", "asa_kind": "cabinet"}', tall).is_discrete_object


# -- whole synthetic scan ----------------------------------------------------------------------------------------------


def _color_mask(rgb: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    f = rgb.astype(np.float32) / 255.0
    return np.linalg.norm(f - np.asarray(color, dtype=np.float32), axis=-1) < 0.25


class _StubDetector:
    def __call__(self, rgb: np.ndarray, classes: str) -> Detections:
        boxes, scores, labels = [], [], []
        for color, label in ((RED, "bench"), (BLUE, "trash bin")):
            ys, xs = np.nonzero(_color_mask(rgb, color))
            if len(xs) >= 30:
                boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
                scores.append(0.8)
                labels.append(label)
        return Detections(boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4), scores=np.asarray(scores, dtype=np.float32), labels=labels)


class _StubSegmenter:
    def __call__(self, rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        out = np.zeros((len(boxes), *rgb.shape[:2]), dtype=bool)
        for i, (x0, y0, x1, y1) in enumerate(boxes.astype(int)):
            inside = np.zeros(rgb.shape[:2], dtype=bool)
            inside[y0:y1, x0:x1] = True
            red, blue = _color_mask(rgb, RED) & inside, _color_mask(rgb, BLUE) & inside
            out[i] = red if red.sum() >= blue.sum() else blue
        return out


class _StubEmbedder:
    def _shares(self, im: np.ndarray) -> tuple[float, float]:
        return float(_color_mask(im, RED).mean()), float(_color_mask(im, BLUE).mean())

    def image_features(self, images: Sequence[np.ndarray]) -> np.ndarray:
        v = np.array([[*self._shares(im), 0.05] for im in images], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def text_probs(self, images: Sequence[np.ndarray], prompts: Sequence[str]) -> np.ndarray:
        out = np.full((len(images), len(prompts)), 0.01, dtype=np.float32)
        if len(prompts) == len(PRIOR_PROMPTS):
            for i, im in enumerate(images):
                red, blue = self._shares(im)
                out[i, 0 if red >= blue else 4] = 0.9
        return out / out.sum(axis=1, keepdims=True)


class _StubVlm:
    model = "stub-vlm"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, images: Sequence[np.ndarray]) -> str:
        self.calls += 1
        assert images and "asa_kind" in system
        priors = json.loads(re.search(r"priors: (\{.*\})", user).group(1))  # type: ignore[union-attr]
        if next(iter(priors)) == "wooden bench":
            return '{"is_discrete_object": true, "label": "wooden_bench", "desc": "A red bench.", "asa_kind": "bench", "asa_color": ["red"], "asa_material": ["wood"]}'
        return '{"is_discrete_object": true, "label": "trash_bin", "desc": "A blue bin.", "asa_kind": "bin", "asa_color": ["blue"], "asa_material": ["plastic"]}'


class _NoVlm:
    model = "stub-vlm"

    def complete(self, system: str, user: str, images: Sequence[np.ndarray]) -> str:
        raise AssertionError("cached grounding must not ask the VLM again")


def _stub_models(cfg: DetectConfig, device: str) -> DetectionModels:
    return DetectionModels(detector=_StubDetector(), segmenter=_StubSegmenter(), embedder=_StubEmbedder())


def _no_models(cfg: DetectConfig, device: str) -> DetectionModels:
    raise AssertionError("cached stages must not load the models")


def _need_detect_deps() -> None:
    for module in ("arena_simulation_setup", "torch", "cv2", "shapely", "skimage", "scipy"):
        pytest.importorskip(module)


def test_detect_synthetic_scan_to_world_and_resume(tmp_path: Path) -> None:
    _need_detect_deps()
    scan = _write_scan_bundle(tmp_path / "scan")
    before = _tree_digest(scan)
    out, work = tmp_path / "worlds" / "hall", tmp_path / "worlds" / "hall.detect"
    cfg = DetectConfig(device="cpu", image_size=128, camera_spacing_m=1.5, cluster=ClusterConfig(min_gaussians=40))
    first = ScanDetector(scan, out, work, cfg, vlm=None, models_factory=_stub_models, log=lambda _m: None).run(candidates_only=True)
    assert first.candidates == 2 and not out.exists() and "grounding_and_carving" not in first.stages
    vlm = _StubVlm()
    summary = ScanDetector(scan, out, work, cfg, vlm=vlm, models_factory=_no_models, resume=True, log=lambda _m: None).run()  # type: ignore[arg-type]

    assert _tree_digest(scan) == before, "the scan bundle must stay untouched"
    assert summary.cameras >= 8 and summary.views_kept > 0 and summary.masks_lifted >= 4, (summary.cameras, summary.views_kept, summary.masks_lifted)
    carved = {o["name"]: o for o in summary.carved}
    assert set(carved) == {"wooden_bench_002", "trash_bin_001"}, summary.carved
    assert carved["wooden_bench_002"]["asa_kind"] == "bench" and carved["trash_bin_001"]["asa_kind"] == "bin"
    assert abs(carved["wooden_bench_002"]["x"] - 4.0) < 0.2 and abs(carved["wooden_bench_002"]["y"] - 3.9) < 0.2
    assert abs(carved["trash_bin_001"]["x"] - 9.0) < 0.2 and abs(carved["trash_bin_001"]["y"] - 1.0) < 0.2
    assert vlm.calls == summary.candidates == 2
    assert set(summary.stages) == {"load", "floor", "ortho", "tactile", "candidates", "grounding_and_carving", "post"}
    assert summary.stages["candidates"].cached
    assert summary.post is not None and summary.post.carved_objects_found == 2

    world = yaml.safe_load((out / "world.yaml").read_text(encoding="utf-8"))
    objs = world["levels"][0]["objects"]
    assert [o["name"] for o in objs] == ["hall_scan", "trash_bin_001", "wooden_bench_002"]
    assert objs[1]["model"] == "Common/Object/trash_bin_001" and set(objs[1]["pose"]) == {"x", "y", "z", "yaw"}
    for name in carved:
        ann = out / "assets" / "Common" / "Object" / name / ANNOTATION_NAME
        assert lint_file(ann, load_spec()) == []
    kg = yaml.safe_load((out / "kg.yaml").read_text(encoding="utf-8"))
    assert {"id": "obj:trash_bin_001", "props": {"label": "A blue bin."}} in kg["entities"]
    report = json.loads((work / "report.json").read_text(encoding="utf-8"))
    assert report["stages"]["candidates"]["seconds"] >= 0.0
    audit = json.loads((work / "grounding.json").read_text(encoding="utf-8"))
    assert all(r["accepted"] and len(r["prompt_sha"]) == 16 for r in audit.values())

    again = ScanDetector(scan, out, work, cfg, vlm=_NoVlm(), models_factory=_no_models, resume=True, log=lambda _m: None).run()  # type: ignore[arg-type]
    assert [o["name"] for o in again.carved] == ["trash_bin_001", "wooden_bench_002"]
    assert all(again.stages[s].cached for s in ("floor", "ortho", "tactile", "candidates"))

    with pytest.raises(ValueError, match="another scan or detection config"):
        ScanDetector(scan, out, work, DetectConfig(device="cpu", image_size=96), vlm=_NoVlm(), models_factory=_no_models, resume=True, log=lambda _m: None).run()  # type: ignore[arg-type]
    shutil.rmtree(scan / "assets" / "Common" / "Wall")
    with pytest.raises(ValueError, match="kinds Arena cannot resolve.*scan_boundary"):
        ScanDetector(scan, tmp_path / "worlds" / "other", tmp_path / "worlds" / "other.detect", cfg, vlm=_NoVlm(), log=lambda _m: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must lie outside"):
        ScanDetector(scan, scan / "world_out", work, cfg, vlm=_NoVlm(), log=lambda _m: None)  # type: ignore[arg-type]


def test_detect_cli_refuses_without_local_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from arena_assets.__main__ import app

    scan = _write_scan_bundle(tmp_path / "scan")
    cli = CliRunner()
    env = {"NO_COLOR": "1", "TERM": "dumb"}
    res = cli.invoke(app, ["splat-segment", str(scan), "--detect"], env=env)
    assert res.exit_code == 1 and "--detect needs --out-world" in res.output
    monkeypatch.delenv("LLM_API_ENDPOINT", raising=False)
    res = cli.invoke(app, ["splat-segment", str(scan), "--detect", "--out-world", str(tmp_path / "w")], env=env)
    assert res.exit_code == 1 and "LLM_API_ENDPOINT is not set" in res.output
    monkeypatch.setenv("LLM_API_ENDPOINT", "https://8.8.8.8")
    res = cli.invoke(app, ["splat-segment", str(scan), "--detect", "--out-world", str(tmp_path / "w")], env=env)
    assert res.exit_code == 1 and "--allow-remote-vlm" in res.output
    assert not (tmp_path / "w").exists()
