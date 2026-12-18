"""Local 2D foundation models for scan detection: open-vocabulary boxes, box-prompted masks, and image/text embeddings.

The interfaces are small protocols so tests and other backends can stand in; the Hugging Face implementations load their
weights locally (downloading them once) and never send images anywhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch

DEFAULT_DETECTOR = "IDEA-Research/grounding-dino-base"
DEFAULT_SEGMENTER = "facebook/sam2.1-hiera-large"
DEFAULT_EMBEDDER = "google/siglip-base-patch16-384"


@dataclass(frozen=True)
class Detections:
    """Boxes ``(K, 4)`` as ``x0, y0, x1, y1`` pixels, their scores ``(K,)``, and the class phrase each matched."""

    boxes: np.ndarray
    scores: np.ndarray
    labels: list[str]


class Detector(Protocol):
    def __call__(self, rgb: np.ndarray, classes: str) -> Detections: ...


class Segmenter(Protocol):
    def __call__(self, rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """``(K, H, W)`` bool masks, one per box."""
        ...


class Embedder(Protocol):
    def image_features(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """``(N, D)`` unit-length image embeddings."""
        ...

    def text_probs(self, images: Sequence[np.ndarray], prompts: Sequence[str]) -> np.ndarray:
        """``(N, P)`` zero-shot probabilities of each prompt per image (softmax over the prompts)."""
        ...


@dataclass
class DetectionModels:
    """The three 2D models detection runs per view, freed together with ``close``."""

    detector: Detector
    segmenter: Segmenter
    embedder: Embedder
    names: dict[str, str] = field(default_factory=dict)

    def close(self) -> None:
        for model in (self.detector, self.segmenter, self.embedder):
            closer = getattr(model, "close", None)
            if callable(closer):
                closer()
        _empty_cuda_cache()


def _empty_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _require_transformers() -> ModuleType:
    try:
        import transformers
    except ImportError as e:
        raise RuntimeError("scan detection needs torch and transformers, pip install './src[detect]'") from e
    return transformers


class HfGroundingDino:
    """Grounding DINO zero-shot boxes for a ``" . "``-separated class phrase list."""

    def __init__(self, model_id: str, device: str, *, box_threshold: float = 0.27, text_threshold: float = 0.23) -> None:
        tf = _require_transformers()
        self._device = device
        self._proc: Any = tf.AutoProcessor.from_pretrained(model_id)
        self._model: Any = tf.AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self._box_threshold = box_threshold
        self._text_threshold = text_threshold

    def __call__(self, rgb: np.ndarray, classes: str) -> Detections:
        import torch

        h, w = rgb.shape[:2]
        with torch.inference_mode():
            inputs = self._proc(images=Image.fromarray(rgb), text=classes, return_tensors="pt").to(self._device)
            out = self._model(**inputs)
            try:
                det = self._proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=self._box_threshold, text_threshold=self._text_threshold, target_sizes=[(h, w)])[0]
            except TypeError:
                det = self._proc.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=self._box_threshold, text_threshold=self._text_threshold, target_sizes=[(h, w)])[0]
        raw_labels = det.get("text_labels", det.get("labels", []))
        return Detections(
            boxes=det["boxes"].float().cpu().numpy().reshape(-1, 4),
            scores=det["scores"].float().cpu().numpy().reshape(-1),
            labels=[str(x).strip() for x in raw_labels],
        )

    def close(self) -> None:
        self._model = None


class HfSam2:
    """SAM 2 masks prompted by boxes, one mask per box."""

    def __init__(self, model_id: str, device: str) -> None:
        tf = _require_transformers()
        self._device = device
        self._proc: Any = tf.Sam2Processor.from_pretrained(model_id)
        self._model: Any = tf.Sam2Model.from_pretrained(model_id).to(device).eval()

    def __call__(self, rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        import torch

        h, w = rgb.shape[:2]
        if len(boxes) == 0:
            return np.zeros((0, h, w), dtype=bool)
        with torch.inference_mode():
            inputs = self._proc(images=Image.fromarray(rgb), input_boxes=[np.asarray(boxes, dtype=np.float32).tolist()], return_tensors="pt").to(self._device)
            out = self._model(**inputs, multimask_output=False)
            masks = self._proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        return masks[:, 0].numpy() > 0.0

    def close(self) -> None:
        self._model = None


class HfSiglip:
    """SigLIP image embeddings and zero-shot prompt probabilities."""

    def __init__(self, model_id: str, device: str) -> None:
        tf = _require_transformers()
        self._device = device
        self._proc: Any = tf.AutoProcessor.from_pretrained(model_id)
        self._model: Any = tf.AutoModel.from_pretrained(model_id).to(device).eval()

    def _image_tensor(self, images: Sequence[np.ndarray]) -> torch.Tensor:
        import torch.nn.functional as F

        inputs = self._proc(images=[Image.fromarray(np.asarray(im, dtype=np.uint8)) for im in images], return_tensors="pt").to(self._device)
        feats = self._model.get_image_features(**inputs)
        if not hasattr(feats, "shape"):
            feats = feats.pooler_output
        return F.normalize(feats.float(), dim=-1)

    def image_features(self, images: Sequence[np.ndarray]) -> np.ndarray:
        import torch

        if not images:
            return np.zeros((0, 0), dtype=np.float32)
        with torch.inference_mode():
            return self._image_tensor(images).cpu().numpy()

    def text_probs(self, images: Sequence[np.ndarray], prompts: Sequence[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if not images:
            return np.zeros((0, len(prompts)), dtype=np.float32)
        with torch.inference_mode():
            t_in = self._proc(text=list(prompts), padding="max_length", return_tensors="pt").to(self._device)
            t_feat = self._model.get_text_features(**t_in)
            if not hasattr(t_feat, "shape"):
                t_feat = t_feat.pooler_output
            t_feat = F.normalize(t_feat.float(), dim=-1)
            logits = self._image_tensor(images) @ t_feat.T * self._model.logit_scale.exp() + self._model.logit_bias
            return torch.softmax(logits, dim=-1).float().cpu().numpy()

    def close(self) -> None:
        self._model = None


def load_detection_models(
    *,
    detector: str = DEFAULT_DETECTOR,
    segmenter: str = DEFAULT_SEGMENTER,
    embedder: str = DEFAULT_EMBEDDER,
    device: str | None = None,
) -> DetectionModels:
    """Load the three Hugging Face models onto ``device`` (the GPU when torch sees one)."""
    dev = device or default_device()
    return DetectionModels(
        detector=HfGroundingDino(detector, dev),
        segmenter=HfSam2(segmenter, dev),
        embedder=HfSiglip(embedder, dev),
        names={"detector": detector, "segmenter": segmenter, "embedder": embedder},
    )
