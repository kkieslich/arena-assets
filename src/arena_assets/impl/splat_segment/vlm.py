"""VLM grounding of 3D object candidates through a local OpenAI-compatible endpoint (``LLM_API_ENDPOINT``).

Scan crops are private data: the endpoint must be on this machine or the local network unless the caller explicitly
allows a remote one. Without ``LLM_API_ENDPOINT`` nothing is sent anywhere (there is no hosted fallback).
"""

from __future__ import annotations

import base64
import hashlib
import io
import ipaddress
import json
import os
import re
import socket
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from arena_assets.impl.splat_segment.grounding import VALID_DEMAND_CLASSES, asa_object_vocabulary, auto_brighten_rgb
from arena_assets.impl.splat_segment.lifting import SegmentedObject3D

ENDPOINT_ENV = "LLM_API_ENDPOINT"
DEFAULT_VLM = "Qwen/Qwen2.5-VL-7B-Instruct"
_API_KEY = "sk-local"
"""The key ``arena_simulation_setup.utils.llm`` and Arena's ``vllm`` feature (LiteLLM ``master_key``) use for the local endpoint."""

PRIOR_PROMPTS: tuple[tuple[str, str], ...] = (
    ("wooden bench", "a photo of a wooden bench or long seating bench"),
    ("office chair", "a photo of a rolling office chair with seat and backrest"),
    ("dining chair", "a photo of a dining chair or study chair"),
    ("study table", "a photo of a rectangular study table or desk"),
    ("cylindrical trash bin", "a photo of a cylindrical trash bin or wastebasket"),
    ("recycling bin station", "a photo of a multi-colored recycling bin station"),
    ("beverage vending machine", "a photo of a drink or snack vending machine cabinet with bottles or cans"),
    ("touchscreen information kiosk", "a photo of a self-service touchscreen information or payment kiosk terminal"),
    ("advertising sign stand", "a photo of a freestanding printed advertising poster stand or signboard"),
    ("potted plant", "a photo of a potted green plant or floor planter"),
    ("structural pillar", "a photo of a plain concrete structural building pillar or column"),
    ("wall", "a photo of a plain architectural wall, glass window frame, or empty floor"),
)
"""Zero-shot SigLIP classes scored on each candidate's views and handed to the VLM as visual priors."""
BACKGROUND_PRIORS = ("structural pillar", "wall")

_PRIOR_TO_OBJECT: dict[str, tuple[str, str, list[str]]] = {
    "wooden bench": ("bench", "wooden_bench", ["sit"]),
    "office chair": ("chair", "office_chair", ["sit"]),
    "dining chair": ("chair", "wooden_chair", ["sit"]),
    "study table": ("table", "study_table", ["touch"]),
    "cylindrical trash bin": ("bin", "trash_bin", ["touch"]),
    "recycling bin station": ("bin", "recycling_bin", ["see"]),
    "beverage vending machine": ("dispenser", "vending_machine", ["touch"]),
    "touchscreen information kiosk": ("counter", "service_kiosk", ["touch"]),
    "advertising sign stand": ("sign", "sign_stand", ["see"]),
    "potted plant": ("plant", "potted_plant", ["see"]),
}


class EndpointError(RuntimeError):
    """The VLM endpoint is missing, not local, unreachable, or does not serve the model."""


def is_local_host(host: str) -> bool:
    """Whether ``host`` is this machine or a private network address (every address it resolves to)."""
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return _private(ipaddress.ip_address(host.strip("[]")))
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    addrs = {info[4][0] for info in infos}
    return bool(addrs) and all(_private(ipaddress.ip_address(str(a).split("%")[0])) for a in addrs)


def _private(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return addr.is_loopback or addr.is_private or addr.is_link_local


def resolve_endpoint(env: Mapping[str, str] | None = None, *, allow_remote: bool = False) -> str:
    """The endpoint root from ``LLM_API_ENDPOINT``, refused when unset or (without ``allow_remote``) not local."""
    environ = os.environ if env is None else env
    raw = (environ.get(ENDPOINT_ENV) or "").strip().rstrip("/")
    if not raw:
        raise EndpointError(f"{ENDPOINT_ENV} is not set: point it at a local OpenAI-compatible VLM server (for example Arena's `arena feature vllm`)")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise EndpointError(f"{ENDPOINT_ENV}={raw!r} is not an http(s) URL")
    if not allow_remote and not is_local_host(parsed.hostname):
        raise EndpointError(f"{ENDPOINT_ENV} host {parsed.hostname!r} is not on this machine or a private network; scan crops stay local unless you pass --allow-remote-vlm")
    return raw


def encode_image(rgb: np.ndarray, max_side: int = 448) -> str:
    """A brightened, downscaled JPEG data URL of an RGB crop."""
    img = Image.fromarray(auto_brighten_rgb(np.asarray(rgb, dtype=np.uint8)))
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class OpenAiChatVlm:
    """Chat completions with images against ``<endpoint>/v1``, greedy decoding."""

    def __init__(self, endpoint: str, model: str, *, timeout_s: float = 300.0, max_tokens: int = 320) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self._timeout = timeout_s
        self._max_tokens = max_tokens

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"{self.endpoint}/v1/{path}", data=data, method="POST" if body is not None else "GET")
        req.add_header("Authorization", f"Bearer {_API_KEY}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as e:
            raise EndpointError(f"VLM endpoint {self.endpoint}: {e}") from e

    def check(self) -> None:
        """Fail early when the endpoint is down or does not serve ``model``."""
        served = [str(m.get("id")) for m in self._request("models").get("data") or [] if isinstance(m, dict)]
        if self.model not in served:
            raise EndpointError(f"VLM endpoint {self.endpoint} serves {served}, not {self.model!r}: pass --vlm-model with one of them")

    def complete(self, system: str, user: str, images: Sequence[np.ndarray]) -> str:
        content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": encode_image(im)}} for im in images]
        content.append({"type": "text", "text": user})
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}], "temperature": 0.0, "max_tokens": self._max_tokens}
        reply = self._request("chat/completions", body)
        try:
            message = reply["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise EndpointError(f"VLM endpoint {self.endpoint}: unexpected reply {str(reply)[:200]}") from e
        content = message.get("content") if isinstance(message, dict) else None
        if not content:
            if isinstance(message, dict) and (message.get("reasoning_content") or message.get("reasoning")):
                raise EndpointError(f"VLM endpoint {self.endpoint}: the reply came back as reasoning with no content; serve {self.model} without a reasoning parser")
            raise EndpointError(f"VLM endpoint {self.endpoint}: empty reply {str(reply)[:200]}")
        return str(content)


def system_prompt() -> str:
    """The annotator instructions, with the ASA facet values of the installed ``asa.yaml``."""
    kinds, _domains, mounts, hois, colors, materials = asa_object_vocabulary()
    return f"""You are a 3D facility digital-twin semantic annotator for Arena / HumanSim.
You are shown 1 to 3 perspective 3D Gaussian Splatting RGB views (with the candidate 3D segment outlined in bright green) plus an optional top-down floor patch, together with:
  - Clean top-3 `SigLIP` zero-shot visual similarity labels and probabilities on the perspective crops, and
  - Exact 3D metric dimensions (`length L x width W x height H` in meters) and height above floor.

Your job is to decide:
1. `is_discrete_object` (boolean):
   - Return `false` ONLY if the green-outlined region is part of the building's permanent structural shell: plain wall surface, glass storefront/window/door frame, load-bearing floor-to-ceiling structural column/pillar, ceiling soffit, staircase/escalator balustrade, floor tiles, or pure rendering noise with no object.
   - Return `true` for EVERY genuine discrete 3D object or fixture — EVEN IF the 3DGS crop is somewhat dark, shadowed, or splat-blurred — whenever the views, 3D dimensions (`L x W x H`), and SigLIP visual priors indicate a real object (bench, chair, stool, sofa, study table, desk, reception counter, service kiosk, signboard/poster stand, trash bin, multi-bin recycling station, drink/snack vending machine, water dispenser, locker, cabinet, potted plant/planter, fire cabinet, barrier/stanchion, cart).
2. `label`: concise lowercase snake_case noun (2-3 words max, e.g. `wooden_bench`, `recycling_bin`, `trash_bin`, `sign_stand`, `service_kiosk`, `vending_machine`, `potted_plant`, `study_table`, `office_chair`, `wooden_chair`).
3. `desc`: one concise sentence describing the object.
4. Canonical ASA tags (strictly from allowed lists):
   - `asa_kind`: ONE of {list(kinds)}. Follow these exact ASA taxonomy rules:
     * Drink, beverage, snack, or refreshment vending machines & water dispensers/coolers MUST use `asa_kind = "dispenser"` (NEVER `"appliance"` or `"equipment"`), with `label = "vending_machine"` (or `"water_dispenser"`).
     * Interactive self-service touchscreen payment, ticketing, directory, or check-in kiosk terminals (where people queue at a screen without drink dispensing) MUST use `asa_kind = "counter"`, with `label = "service_kiosk"`.
     * Passive non-interactive poster boards, bulletin boards, or wayfinding sign stands MUST use `asa_kind = "sign"`, with `label = "sign_stand"` (or `"poster_board"`).
     * Potted plants and planters MUST use `asa_kind = "plant"`, with `label = "potted_plant"`. (Note: an elongated horizontal object with `L >= 1.2 m` and `H <= 0.65 m` is a `bench`, NEVER a `plant`!)
     * Trash, waste, and multi-stream recycling bins MUST use `asa_kind = "bin"`, with `label = "trash_bin"` or `"recycling_bin"`.
     * Multi-person benches/sofas MUST use `asa_kind = "bench"` (or `"sofa"`); single chairs/stools MUST use `asa_kind = "chair"` (or `"stool"`).
   - `asa_mount`: ONE of {list(mounts)}
   - `asa_hoi`: list of 0-2 from {list(hois)}
   - `asa_color`: list of 1-2 from {list(colors)}
   - `asa_material`: list of 1-2 from {list(materials)}
5. `demand_class`: ONE of {list(VALID_DEMAND_CLASSES)} (`fountain` for all drink/snack vending machines & water dispensers [`kind::dispenser`], `counter` for interactive service/payment kiosks & reception counters [`kind::counter`], `desk` for work desks/study tables, `chair` for single chairs/stools, `gathering_area` ONLY for benches/sofas, `inert` for all potted plants [`kind::plant`], trash/recycling bins [`kind::bin`], passive signs [`kind::sign`], cabinets, barriers).
6. `demand_why`: <= 10 words explaining the demand class (no colons).

Reply with valid JSON ONLY, no markdown fences:
{{"is_discrete_object": true, "label": "...", "desc": "...", "asa_kind": "...", "asa_mount": "floor", "asa_hoi": ["..."], "asa_color": ["..."], "asa_material": ["..."], "demand_class": "...", "demand_why": "..."}}"""


@dataclass(frozen=True)
class CandidateFacts:
    """What the VLM is told about a candidate besides its views."""

    num_gaussians: int
    dist_long_wall_m: float
    priors: dict[str, float]

    def top3(self) -> dict[str, float]:
        return dict(sorted(self.priors.items(), key=lambda kv: kv[1], reverse=True)[:3])


def user_prompt(cand: SegmentedObject3D, facts: CandidateFacts) -> str:
    length = max(cand.width, cand.depth)
    width = min(cand.width, cand.depth)
    return (
        f"Candidate ID: {cand.cand_id}\n"
        f"Multi-view consensus: seen in {cand.num_views} views ({facts.num_gaussians} 3D Gaussians)\n"
        f"SigLIP top-3 visual similarity priors: {json.dumps(facts.top3())}\n"
        f"3D metric dimensions (L x W x H): {length:.2f} m x {width:.2f} m x {cand.height:.2f} m\n"
        f"Height band above local floor: z_min={cand.z_min_rel:.2f} m to z_max={cand.z_max_rel:.2f} m\n"
        f"Distance to continuous perimeter wall: {facts.dist_long_wall_m:.2f} m\n"
        f"Dense Gaussians continuing above 2.25m to ceiling in footprint: {cand.reaches_ceiling} (count={cand.upper_column_gaussians})\n"
        "Fuse the visual crops, SigLIP top-3 visual priors, and 3D metric dimensions (L x W x H) to classify strictly according to the JSON schema."
    )


def prompt_sha256(*parts: str) -> str:
    """16-hex digest of the prompt parts, the same provenance hash Arena's scenario and flowedit clients record."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def parse_reply(raw: str) -> dict[str, Any]:
    """The JSON object in a VLM reply (code fences and chatter tolerated); a non-object reply is a rejection."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    for candidate in (text, *re.findall(r"\{.*\}", text, flags=re.DOTALL)):
        try:
            doc = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(doc, dict):
            return doc
    return {"is_discrete_object": False, "why_rejected": "invalid_json"}


def reconcile(payload: dict[str, Any], cand: SegmentedObject3D, priors: Mapping[str, float]) -> dict[str, Any]:
    """Fuse the VLM answer with the SigLIP priors and the 3D size, the way the validated v4 run did.

    (a) A dark or blurred multi-view object the VLM called background is kept when SigLIP is sure it is a known object.
    (b) A long, low "plant" is a bench. (c) A long, tall bin-like object SigLIP calls a recycling station is a bin.
    (d) Dispenser, counter, sign, appliance, and equipment answers are split into vending machine, service kiosk, and
    sign by the words of the answer and the priors.
    """
    out = dict(payload)
    is_obj = bool(out.get("is_discrete_object", False))
    kind = str(out.get("asa_kind", "")).strip().lower().removeprefix("kind::")
    mount = str(out.get("asa_mount", "floor")).strip().lower().removeprefix("mount::")
    length = max(cand.width, cand.depth)
    width = min(cand.width, cand.depth)
    height = cand.height

    bg = sum(float(priors.get(k, 0.0)) for k in BACKGROUND_PRIORS)
    best_cls, best_p = max(((k, float(v)) for k, v in priors.items() if k not in BACKGROUND_PRIORS), key=lambda kv: kv[1], default=("", 0.0))
    if not is_obj and not cand.reaches_ceiling and cand.num_views >= 3 and best_p >= 0.48 and bg <= 0.18 and length <= 3.5 and best_cls in _PRIOR_TO_OBJECT:
        kind, label, hoi = _PRIOR_TO_OBJECT[best_cls]
        is_obj, mount = True, "floor"
        out.update(
            {
                "is_discrete_object": True,
                "asa_kind": kind,
                "asa_mount": "floor",
                "label": label,
                "asa_hoi": hoi,
                "desc": out.get("desc") or f"a {best_cls} ({length:.2f}m x {width:.2f}m x {height:.2f}m)",
                "rescued_by_priors": best_cls,
            }
        )

    if is_obj and kind == "plant" and length >= 1.15 and width <= 0.65 and height <= 0.68:
        kind = "bench"
        out.update({"label": "wooden_bench", "asa_hoi": ["sit"], "desc": f"a long wooden seating bench ({length:.2f}m x {width:.2f}m x {height:.2f}m)"})

    if is_obj and float(priors.get("recycling bin station", 0.0)) >= 0.35 and length >= 1.0 and height >= 0.55:
        kind = "bin"
        out["label"] = "recycling_bin"

    if is_obj and kind in ("dispenser", "counter", "sign", "appliance", "equipment"):
        words = f"{out.get('desc', '')} {out.get('label', '')}".lower()
        p_vend = float(priors.get("beverage vending machine", 0.0))
        p_kiosk = float(priors.get("touchscreen information kiosk", 0.0))
        p_sign = float(priors.get("advertising sign stand", 0.0))
        drink = any(w in words for w in ("beverage", "drink", "bottle", "can", "snack", "water dispenser"))
        screen = any(w in words for w in ("touch screen", "touchscreen", "payment", "information kiosk", "directory", "check-in", "terminal"))
        poster = any(w in words for w in ("poster", "bulletin", "banner", "signboard", "sign stand", "advertising", "notice", "printed"))
        if mount == "wall" and (poster or width <= 0.22):
            kind, out["label"] = "sign", "wall_poster"
        elif (poster and not drink and not screen) or (p_sign > 1.30 * max(p_vend, p_kiosk) and width <= 0.36 and not drink):
            kind, out["label"] = "sign", "sign_stand"
        elif (screen and not drink) or (p_kiosk > 1.25 * p_vend and not drink):
            kind, out["label"] = "counter", "service_kiosk"
        else:
            kind, out["label"] = "dispenser", "vending_machine"

    out["is_discrete_object"] = is_obj
    if kind:
        out["asa_kind"] = kind
    out["asa_mount"] = mount
    return out


def reject_reason(payload: Mapping[str, Any], cand: SegmentedObject3D) -> str:
    """Why a reconciled answer is not carved (empty when it is): background, structure, or a ceiling fixture."""
    if not payload.get("is_discrete_object", False):
        return "vlm_background_or_structure"
    kind = str(payload.get("asa_kind", ""))
    if kind == "structure":
        return "asa_kind_structure"
    if cand.z_min_rel > 1.75 and str(payload.get("asa_mount", "")) == "ceiling":
        return "ceiling_fixture"
    return ""
