"""Find 0.30 m four-rib tactile guidance strips on a 2 cm/px top-down floor orthomosaic.

1. A 12-orientation bank of compact 4-rib Gabor quadrature filters (7.8 cm rib pitch) scored over three disjoint
   sub-bands of the strip against its smooth flanks; dark striped granite borders and single grout seams score zero.
2. Hysteresis on that response, skeleton tracing, and splitting where the skeleton leaves the rib direction
   (``|cos| >= 0.85``), with short corner bevels snapped to sharp corners.
3. A zero-shot image check of each piece (``semantic_scorer``) unless its rib response alone is strong.
4. Linking: collinear spines bridged across gaps the rib response confirms, open ends followed along weak ribs,
   L and T junctions closed, overlaps removed, and isolated short pieces pruned.

Needs torch, OpenCV, shapely, and scikit-image (``pip install './src[detect]'``).
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import attrs
import numpy as np

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

N_ANGLES = 12
PIXEL_M = 0.02
"""The filter bank is tuned in pixels of this size."""


@attrs.frozen
class TactileConfig:
    """Tunable limits of tactile strip extraction; the defaults are the ones tuned on a full station scan."""

    pixel_m: float = PIXEL_M
    strip_width_m: float = 0.30
    min_rib_alignment_cos: float = 0.85
    min_mean_rib_score: float = 0.415
    min_semantic_prob: float = 0.40
    wall_buffer_m: float = 0.18
    min_spine_length_m: float = 3.60
    """Shorter pieces survive only when both ends lie near two different spines this long."""
    min_backbone_length_m: float = 4.20
    min_backbone_span_m: float = 3.80
    """A connected group of strips stays when its total length or its extent reaches these."""


@attrs.frozen
class TactilePolyline:
    """One tactile guidance strip in world coordinates."""

    name: str
    path: list[tuple[float, float]]
    width: float = 0.30
    kind: str = "guidance"
    length_m: float = 0.0
    mean_rib_score: float = 0.0
    semantic_prob: float = 1.0


SemanticPatchScorer = Callable[[Sequence[np.ndarray]], float]
"""Probability that RGB orthomosaic crops centred on a strip show tactile paving."""
WallSegment2D = tuple[tuple[float, float], tuple[float, float]]

_Coords = list[list[float]]


def _require_deps() -> None:
    missing = [m for m in ("torch", "cv2", "shapely", "skimage") if importlib.util.find_spec(m) is None]
    if missing:
        raise ImportError(f"tactile strip extraction needs {', '.join(missing)}: pip install './src[detect]'")


def compute_tactile_rib_response(rgb_img: np.ndarray, valid_floor: np.ndarray, *, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel 4-rib strip response and the index ``k`` of its winning rib direction ``theta = k * pi / 12``.

    Responses outside ``valid_floor`` and on dark, unevenly lit, or coloured floor are zero. Convolutions run in
    bfloat16 on ``device`` (the GPU when torch sees one).
    """
    _require_deps()
    import torch
    import torch.nn.functional as F

    h, w, _ = rgb_img.shape
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    rgb_f = torch.from_numpy(np.ascontiguousarray(rgb_img)).to(dev, dtype=torch.float32)
    lum = (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]).unsqueeze(0).unsqueeze(0)
    c_max = rgb_f.max(dim=-1).values
    c_min = rgb_f.min(dim=-1).values
    sat = ((c_max - c_min) / (c_max + 1e-4)).unsqueeze(0).unsqueeze(0)
    del rgb_f, c_max, c_min

    # ~2 m background brightness, 0.30 m strip brightness, and the brightness of the rib crests
    lum_ds = F.avg_pool2d(lum, kernel_size=4, stride=4)
    bg_ds = F.avg_pool2d(F.pad(lum_ds, (12, 12, 12, 12), mode="replicate"), kernel_size=25, stride=1)
    lum_bg = F.interpolate(bg_ds, size=(h, w), mode="bilinear", align_corners=False)
    lum_15 = F.avg_pool2d(F.pad(lum, (7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1)
    lum_crest = F.max_pool2d(F.pad(lum, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    lum_crest_15 = F.avg_pool2d(F.pad(lum_crest, (7, 7, 7, 7), mode="replicate"), kernel_size=15, stride=1)
    del lum_ds, bg_ds, lum_crest

    # 7 x 7 px Gabor support (a 1-3 px seam cannot fill all three sub-bands), 23 x 23 band kernels at 4 cm
    g7 = torch.arange(-3, 4, device=dev, dtype=torch.float32)
    yy7, xx7 = torch.meshgrid(g7, g7, indexing="ij")
    g23 = torch.arange(-11, 12, device=dev, dtype=torch.float32) * 2.0
    yy23, xx23 = torch.meshgrid(g23, g23, indexing="ij")

    h2, w2 = h // 2, w // 2
    lum_2 = F.avg_pool2d(lum, kernel_size=2, stride=2)
    lum_15_2 = F.avg_pool2d(lum_15, kernel_size=2, stride=2)
    lum_bg_2 = F.avg_pool2d(lum_bg, kernel_size=2, stride=2)
    best_resp_2 = torch.zeros((h2, w2), device=dev, dtype=torch.float32)
    best_ang_2 = torch.zeros((h2, w2), device=dev, dtype=torch.uint8)

    omega = 2.0 * math.pi / 3.90
    sigma_n = 1.30
    sigma_u = 1.85
    lum_bf16 = F.pad(lum.to(torch.bfloat16), (3, 3, 3, 3), mode="replicate")

    def unit(k: torch.Tensor) -> torch.Tensor:
        k = k - k.mean()
        return k / (k.abs().sum() + 1e-8)

    for k in range(N_ANGLES):
        theta = k * math.pi / N_ANGLES
        ux, uy = math.cos(theta), math.sin(theta)
        nx, ny = -uy, ux

        # Quadrature pair across the ribs, and the same pair along them to cancel isotropic texture
        u7 = xx7 * ux + yy7 * uy
        n7 = xx7 * nx + yy7 * ny
        env_par = torch.exp(-0.5 * ((n7 / sigma_n) ** 2 + (u7 / sigma_u) ** 2))
        env_ort = torch.exp(-0.5 * ((u7 / sigma_n) ** 2 + (n7 / sigma_u) ** 2))
        gk = torch.stack([unit(env_par * torch.cos(omega * n7)), unit(env_par * torch.sin(omega * n7)), unit(env_ort * torch.cos(omega * u7)), unit(env_ort * torch.sin(omega * u7))], dim=0)
        resp4 = F.conv2d(lum_bf16, gk.unsqueeze(1).to(torch.bfloat16)).float()
        q_par = torch.hypot(resp4[:, 0:1], resp4[:, 1:2])
        q_ort = torch.hypot(resp4[:, 2:3], resp4[:, 3:4])
        e_rib = torch.clamp(q_par - 0.65 * q_ort, min=0.0)
        e_rib_2 = F.avg_pool2d(e_rib, kernel_size=2, stride=2).to(torch.bfloat16)
        del resp4, q_par, q_ort, e_rib

        # Three disjoint sub-bands across the strip and the 0.20-0.41 m flanks, over a 0.80 m run
        u23 = xx23 * ux + yy23 * uy
        n23 = xx23 * nx + yy23 * ny
        along_ok = u23.abs() <= 20.0
        kernels = torch.stack(
            [
                (along_ok & (n23 >= -7.8) & (n23 <= -4.2)).float(),
                (along_ok & (n23.abs() <= 2.2)).float(),
                (along_ok & (n23 >= 4.2) & (n23 <= 7.8)).float(),
                (along_ok & (n23 >= -20.5) & (n23 <= -10.0)).float(),
                (along_ok & (n23 >= 10.0) & (n23 <= 20.5)).float(),
            ],
            dim=0,
        )
        kernels = kernels / (kernels.sum(dim=(-1, -2), keepdim=True) + 1e-8)
        bands = F.conv2d(F.pad(e_rib_2, (11, 11, 11, 11), mode="replicate"), kernels.unsqueeze(1).to(torch.bfloat16))[0].float()
        e_in_l, e_ctr, e_in_r, e_out_l, e_out_r = bands[0], bands[1], bands[2], bands[3], bands[4]
        flank_lums = F.conv2d(F.pad(lum_2.to(torch.bfloat16), (11, 11, 11, 11), mode="replicate"), kernels[3:5].unsqueeze(1).to(torch.bfloat16))[0].float()
        lum_fl_l, lum_fl_r = flank_lums[0], flank_lums[1]

        core = torch.minimum(e_ctr, torch.minimum(e_in_l, e_in_r))
        fl_min = torch.minimum(e_out_l, e_out_r)
        fl_max = torch.maximum(e_out_l, e_out_r)
        score = torch.clamp(core - 1.15 * fl_min - 0.80 * fl_max, min=0.0)

        # Outer border of a dark striped block: the strip is dark and one flank lies inside the block
        dark_border = (lum_15_2[0, 0] < 0.905 * lum_bg_2[0, 0]) & (torch.minimum(lum_fl_l, lum_fl_r) < 0.885 * lum_bg_2[0, 0]) & (fl_max > 0.42 * core)
        score = torch.where(dark_border, torch.zeros_like(score), score)
        # A slot between two dark blocks keeps only a strong response
        score = torch.where(torch.maximum(lum_fl_l, lum_fl_r) < (0.89 * lum_bg_2[0, 0]), score * 0.55, score)
        score = score / (0.035 * lum_bg_2[0, 0] + 1.2)

        better = score > best_resp_2
        best_resp_2 = torch.where(better, score, best_resp_2)
        best_ang_2 = torch.where(better, torch.tensor(k, device=dev, dtype=torch.uint8), best_ang_2)
        del e_rib_2, bands, flank_lums, score

    del lum_bf16, lum_2, lum_15_2, lum_bg_2
    best_resp = F.interpolate(best_resp_2[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    best_ang = F.interpolate(best_ang_2[None, None].float(), size=(h, w), mode="nearest")[0, 0].to(torch.uint8)
    del best_resp_2, best_ang_2

    valid_t = torch.from_numpy(np.ascontiguousarray(valid_floor, dtype=bool)).to(dev)
    keep = valid_t & (lum_bg[0, 0] >= 48.0) & (lum_15[0, 0] >= 0.78 * lum_bg[0, 0]) & (lum_crest_15[0, 0] >= 0.885 * lum_bg[0, 0]) & (sat[0, 0] < 0.25)
    best_resp = torch.where(keep, best_resp, torch.zeros_like(best_resp))
    resp_np = best_resp.cpu().numpy()
    ang_np = best_ang.cpu().numpy()
    del lum, sat, lum_bg, lum_15, lum_crest_15, best_resp, best_ang, valid_t, keep
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return resp_np, ang_np


def _trace_skeleton_polylines(skel: np.ndarray, min_spur_px: int = 22, min_component_span_px: int = 32) -> list[list[tuple[int, int]]]:
    """An 8-connected skeleton as pixel chains ``[(col, row), ...]``: short spurs pruned, near-straight chains joined at junctions."""
    ys, xs = np.nonzero(skel)
    if len(xs) == 0:
        return []
    pts = set(zip(xs.tolist(), ys.tolist(), strict=True))
    nbr_offsets = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {(x, y): [(x + dx, y + dy) for dx, dy in nbr_offsets if (x + dx, y + dy) in pts] for x, y in pts}

    for _ in range(4):
        removed_any = False
        for ep in [p for p, nbrs in adj.items() if len(nbrs) == 1]:
            if ep not in adj or len(adj[ep]) != 1:
                continue
            chain = [ep]
            curr = ep
            prev: tuple[int, int] | None = None
            while len(chain) <= min_spur_px:
                nbrs = [n for n in adj.get(curr, []) if n != prev]
                if not nbrs:
                    break
                nxt = nbrs[0]
                if len(adj.get(nxt, [])) != 2:
                    if len(adj.get(nxt, [])) >= 3:
                        for p_rem in chain:
                            for nb in list(adj.get(p_rem, [])):
                                if nb in adj and p_rem in adj[nb]:
                                    adj[nb].remove(p_rem)
                            adj.pop(p_rem, None)
                        removed_any = True
                    break
                chain.append(nxt)
                prev, curr = curr, nxt
        if not removed_any:
            break

    def edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    chains: list[list[tuple[int, int]]] = []
    for u in [p for p, nbrs in adj.items() if len(nbrs) != 2]:
        for v in adj.get(u, []):
            ek = edge_key(u, v)
            if ek in visited:
                continue
            visited.add(ek)
            path = [u, v]
            prev_p, curr_p = u, v
            while len(adj.get(curr_p, [])) == 2:
                n0, n1 = adj[curr_p]
                nxt = n1 if n0 == prev_p else n0
                ek2 = edge_key(curr_p, nxt)
                if ek2 in visited:
                    break
                visited.add(ek2)
                path.append(nxt)
                prev_p, curr_p = curr_p, nxt
            chains.append(path)

    chains = [ch for ch in chains if len(ch) >= 14]
    merged = True
    while merged:
        merged = False
        endpoint_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for idx, ch in enumerate(chains):
            endpoint_map.setdefault(ch[0], []).append((idx, 0))
            endpoint_map.setdefault(ch[-1], []).append((idx, -1))
        for pt, refs in list(endpoint_map.items()):
            if len(refs) < 2 or len(refs) > 4:
                continue
            best_pair = None
            best_cos = 0.84
            for i in range(len(refs)):
                for j in range(i + 1, len(refs)):
                    idx_a, end_a = refs[i]
                    idx_b, end_b = refs[j]
                    if idx_a == idx_b:
                        continue
                    ca, cb = chains[idx_a], chains[idx_b]
                    pa = ca[min(8, len(ca) - 1)] if end_a == 0 else ca[max(0, len(ca) - 9)]
                    pb = cb[min(8, len(cb) - 1)] if end_b == 0 else cb[max(0, len(cb) - 9)]
                    va = (pt[0] - pa[0], pt[1] - pa[1])
                    vb = (pb[0] - pt[0], pb[1] - pt[1])
                    na, nb = math.hypot(*va), math.hypot(*vb)
                    if na < 1e-3 or nb < 1e-3:
                        continue
                    cos_ang = (va[0] * vb[0] + va[1] * vb[1]) / (na * nb)
                    if cos_ang > best_cos:
                        best_cos = cos_ang
                        best_pair = (idx_a, end_a, idx_b, end_b)
            if best_pair is not None:
                idx_a, end_a, idx_b, end_b = best_pair
                ca = list(reversed(chains[idx_a])) if end_a == 0 else list(chains[idx_a])
                cb = list(chains[idx_b]) if end_b == 0 else list(reversed(chains[idx_b]))
                for rm in sorted([idx_a, idx_b], reverse=True):
                    chains.pop(rm)
                chains.append(ca + cb[1:])
                merged = True
                break

    kept: list[list[tuple[int, int]]] = []
    for ch in chains:
        xs_c = [p[0] for p in ch]
        ys_c = [p[1] for p in ch]
        span = math.hypot(max(xs_c) - min(xs_c), max(ys_c) - min(ys_c))
        if len(ch) >= min_component_span_px or span >= min_component_span_px * 0.75:
            kept.append(ch)
    return kept


class _Ortho:
    """The orthomosaic frame and its response maps: column 0 at ``x_min``, row 0 at ``y_max``."""

    def __init__(self, resp: np.ndarray, ang: np.ndarray, valid: np.ndarray, x_min: float, y_max: float, res: float) -> None:
        self.resp = resp
        self.ang = ang
        self.valid = valid
        self.h, self.w = resp.shape
        self.x_min = x_min
        self.y_max = y_max
        self.res = res
        self.ang_cos = np.array([math.cos(k * math.pi / N_ANGLES) for k in range(N_ANGLES)], dtype=np.float32)
        self.ang_sin = np.array([math.sin(k * math.pi / N_ANGLES) for k in range(N_ANGLES)], dtype=np.float32)

    def px(self, wx: float, wy: float) -> tuple[int, int]:
        return int(round((wx - self.x_min) / self.res)), int(round((self.y_max - wy) / self.res))

    def inside(self, c: int, r: int) -> bool:
        return 0 <= r < self.h and 0 <= c < self.w

    def on_floor(self, wx: float, wy: float) -> bool:
        c, r = self.px(wx, wy)
        return self.inside(c, r) and bool(self.valid[r, c])

    def alignment(self, ux_px: float, uy_px: float, k: int) -> float:
        return abs(ux_px * float(self.ang_cos[k]) + uy_px * float(self.ang_sin[k]))

    def segment_rib_alignment(self, pa: list[float], pb: list[float]) -> float:
        """Response-weighted alignment of segment ``pa -> pb`` with the rib direction under it."""
        dx_w, dy_w = pb[0] - pa[0], pb[1] - pa[1]
        length = math.hypot(dx_w, dy_w)
        if length < 1e-4:
            return 0.0
        ux_px, uy_px = dx_w / length, -dy_w / length
        nx_px, ny_px = -uy_px, ux_px
        n_samples = max(4, int(math.ceil(length / 0.06)))
        w_sum = 0.0
        align_sum = 0.0
        for s_i in range(n_samples + 1):
            t = s_i / float(n_samples)
            c0, r0 = self.px(pa[0] + t * dx_w, pa[1] + t * dy_w)
            best_r = -1.0
            best_k = 0
            for off in (-3, -1, 0, 1, 3):
                cs = int(round(c0 + nx_px * off))
                rs = int(round(r0 + ny_px * off))
                if self.inside(cs, rs):
                    rv = float(self.resp[rs, cs])
                    if rv > best_r:
                        best_r = rv
                        best_k = int(self.ang[rs, cs])
            if best_r > 0.02:
                align_sum += best_r * self.alignment(ux_px, uy_px, best_k)
                w_sum += best_r
        return align_sum / w_sum if w_sum > 1e-6 else 0.0

    def oriented_rib(self, wx: float, wy: float, ux_w: float, uy_w: float, min_r: float) -> tuple[bool, float, float]:
        """Whether rib response of at least ``min_r`` running along ``(ux_w, uy_w)`` lies within 0.12 m across; the best response and its offset."""
        ux_px, uy_px = ux_w, -uy_w
        nx_w, ny_w = -uy_w, ux_w
        best_r = -1.0
        best_off = 0.0
        hit = False
        for off_m in (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12):
            cx, cy = self.px(wx + nx_w * off_m, wy + ny_w * off_m)
            if self.inside(cx, cy) and self.valid[cy, cx]:
                rv = float(self.resp[cy, cx])
                if rv >= min_r and self.alignment(ux_px, uy_px, int(self.ang[cy, cx])) >= 0.85:
                    hit = True
                    if rv > best_r:
                        best_r = rv
                        best_off = off_m
        return hit, best_r, best_off


def _split_by_rib_orientation(chains: list[list[tuple[int, int]]], ortho: _Ortho, min_align_cos: float) -> list[_Coords]:
    """World polylines of the chains, split where a segment of 0.42 m or more leaves the rib direction; corner bevels between two perpendicular legs become sharp corners."""
    import shapely

    res, x_min, y_max = ortho.res, ortho.x_min, ortho.y_max
    valid_polylines: list[_Coords] = []
    for ch in chains:
        ln = shapely.LineString([(x_min + (c + 0.5) * res, y_max - (r + 0.5) * res) for c, r in ch]).simplify(0.08, preserve_topology=False)
        if ln.is_empty or ln.length < 0.55:
            continue
        coords = [[float(x), float(y)] for x, y in ln.coords]
        n_seg = len(coords) - 1
        seg_ok: list[bool] = []
        seg_len: list[float] = []
        for m in range(n_seg):
            length = math.hypot(coords[m + 1][0] - coords[m][0], coords[m + 1][1] - coords[m][1])
            al_m = ortho.segment_rib_alignment(coords[m], coords[m + 1])
            seg_len.append(length)
            seg_ok.append(al_m >= min_align_cos if length >= 0.42 else al_m >= 0.65)
        for m in range(1, n_seg - 1):
            if seg_len[m] < 0.45 and seg_ok[m - 1] and seg_ok[m + 1]:
                seg_ok[m] = True

        cur: _Coords = []
        for m in range(n_seg):
            if seg_ok[m]:
                cur = [coords[m], coords[m + 1]] if not cur else [*cur, coords[m + 1]]
            else:
                if len(cur) >= 2 and shapely.LineString(cur).length >= 0.58:
                    valid_polylines.append(cur)
                cur = []
        if len(cur) >= 2 and shapely.LineString(cur).length >= 0.58:
            valid_polylines.append(cur)

    sharpened: list[_Coords] = []
    for poly in valid_polylines:
        pts = [list(p) for p in poly]
        changed = True
        while changed and len(pts) >= 4:
            changed = False
            for m in range(1, len(pts) - 2):
                d_bevel = math.hypot(pts[m + 1][0] - pts[m][0], pts[m + 1][1] - pts[m][1])
                d_prev = math.hypot(pts[m][0] - pts[m - 1][0], pts[m][1] - pts[m - 1][1])
                d_next = math.hypot(pts[m + 2][0] - pts[m + 1][0], pts[m + 2][1] - pts[m + 1][1])
                if d_bevel < 0.48 and d_prev >= 0.45 and d_next >= 0.45:
                    u1 = ((pts[m][0] - pts[m - 1][0]) / d_prev, (pts[m][1] - pts[m - 1][1]) / d_prev)
                    u2 = ((pts[m + 2][0] - pts[m + 1][0]) / d_next, (pts[m + 2][1] - pts[m + 1][1]) / d_next)
                    det = u1[0] * (-u2[1]) - u1[1] * (-u2[0])
                    if abs(u1[0] * u2[0] + u1[1] * u2[1]) <= 0.35 and abs(det) > 0.5:
                        rhs_x = pts[m + 2][0] - pts[m - 1][0]
                        rhs_y = pts[m + 2][1] - pts[m - 1][1]
                        t_int = (rhs_x * (-u2[1]) - rhs_y * (-u2[0])) / det
                        cx_int = pts[m - 1][0] + t_int * u1[0]
                        cy_int = pts[m - 1][1] + t_int * u1[1]
                        if math.hypot(cx_int - pts[m][0], cy_int - pts[m][1]) < 0.65:
                            pts = [*pts[:m], [cx_int, cy_int], *pts[m + 2 :]]
                            changed = True
                            break
        sharpened.append(pts)
    return sharpened


def _score_polylines(rgb: np.ndarray, polylines: list[_Coords], ortho: _Ortho, scorer: SemanticPatchScorer | None) -> list[dict[str, Any]]:
    """Rib response along each polyline (0.25 m trimmed off both ends) and the scorer's probability on up to five 1.12 m crops."""
    import shapely

    half_crop = 28
    out: list[dict[str, Any]] = []
    for coords in polylines:
        line = shapely.LineString(coords)
        rib: list[float] = []
        for d_s in np.linspace(min(0.25, line.length * 0.2), max(0.0, line.length - 0.25), max(3, int(line.length / 0.10))):
            pt = line.interpolate(float(d_s))
            cx, cy = ortho.px(pt.x, pt.y)
            if ortho.inside(cx, cy):
                rib.append(float(ortho.resp[cy, cx]))
        prob = 1.0
        if scorer is not None:
            crops: list[np.ndarray] = []
            n_samp = min(5, max(1, int(line.length // 1.5) + 1))
            for d_c in np.linspace(min(0.35, line.length * 0.25), max(0.0, line.length - 0.35), n_samp):
                pt = line.interpolate(float(d_c))
                cx, cy = ortho.px(pt.x, pt.y)
                x0, x1 = max(0, cx - half_crop), min(ortho.w, cx + half_crop)
                y0, y1 = max(0, cy - half_crop), min(ortho.h, cy + half_crop)
                if x1 - x0 >= 32 and y1 - y0 >= 32:
                    crops.append(rgb[y0:y1, x0:x1])
            prob = float(scorer(crops)) if crops else 0.5
        out.append({"coords": coords, "mean_rib": float(np.mean(rib)) if rib else 0.0, "max_rib": float(np.max(rib)) if rib else 0.0, "prob": prob})
    return out


def _end_leg_dir(coords: _Coords, at_end: int) -> tuple[float, float]:
    """Outward unit tangent of the straight end leg (up to 2.2 m, never across a corner)."""
    if at_end == 0:
        p_tip, p_ref = coords[0], coords[1]
        steps = [(coords[k - 1], coords[k]) for k in range(2, len(coords))]
    else:
        p_tip, p_ref = coords[-1], coords[-2]
        steps = [(coords[k + 1], coords[k]) for k in range(len(coords) - 3, -1, -1)]
    dx0, dy0 = p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]
    n0 = math.hypot(dx0, dy0)
    u0 = (dx0 / n0, dy0 / n0) if n0 > 1e-6 else (1.0, 0.0)
    for outer, inner in steps:
        dxk, dyk = outer[0] - inner[0], outer[1] - inner[1]
        nk = math.hypot(dxk, dyk)
        if nk > 1e-4 and (u0[0] * (dxk / nk) + u0[1] * (dyk / nk)) >= 0.94:
            p_ref = inner
            if math.hypot(p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]) >= 2.2:
                break
        else:
            break
    dx, dy = p_tip[0] - p_ref[0], p_tip[1] - p_ref[1]
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-6 else (1.0, 0.0)


def _simplified(coords: _Coords, tol: float = 0.06) -> _Coords:
    import shapely

    return [[float(x), float(y)] for x, y in shapely.LineString(coords).simplify(tol, preserve_topology=False).coords]


class _Linker:
    """Joins, extends, and prunes the verified strip pieces."""

    def __init__(self, ortho: _Ortho, walls: BaseGeometry, lo_thr: float, cfg: TactileConfig) -> None:
        self.ortho = ortho
        self.walls = walls
        self.lo_thr = lo_thr
        self.cfg = cfg

    def _crosses_wall(self, a: Sequence[float], b: Sequence[float]) -> bool:
        import shapely

        return not self.walls.is_empty and bool(self.walls.intersects(shapely.LineString([a, b])))

    def verify_bridge(self, pa: list[float], pb: list[float], len_a: float, len_b: float) -> tuple[bool, _Coords]:
        """Whether the gap ``pa -> pb`` is floor carrying ribs along it, with waypoints on the strongest ribs."""
        dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        if dist < 0.12:
            return True, []
        if self._crosses_wall(pa, pb):
            return False, []
        n_steps = max(4, int(math.ceil(dist / 0.14)))
        ux_w = (pb[0] - pa[0]) / dist
        uy_w = (pb[1] - pa[1]) / dist
        nx_w, ny_w = -uy_w, ux_w
        valid_hits = 0
        rib_hits = 0
        waypoints: _Coords = []
        for s_i in range(1, n_steps):
            t = s_i / float(n_steps)
            wx = pa[0] + t * (pb[0] - pa[0])
            wy = pa[1] + t * (pb[1] - pa[1])
            c_px, r_px = self.ortho.px(wx, wy)
            if not self.ortho.inside(c_px, r_px):
                return False, []
            if self.ortho.valid[r_px, c_px]:
                valid_hits += 1
            hit, best_r, best_off = self.ortho.oriented_rib(wx, wy, ux_w, uy_w, self.lo_thr * 0.50)
            if hit:
                rib_hits += 1
                if s_i % 10 == 0 and best_r >= self.lo_thr * 0.85:
                    waypoints.append([wx + nx_w * best_off, wy + ny_w * best_off])
        total_inner = float(max(1, n_steps - 1))
        if valid_hits / total_inner < 0.90:
            return False, []
        # A short crossing (a dark band, a blister tile) between two established spines needs no ribs of its own
        if dist <= 2.20 and min(len_a, len_b) >= 1.25:
            return True, waypoints
        if rib_hits / total_inner < 0.38:
            return False, []
        return True, waypoints

    def bridge_collinear(self, segs: list[dict[str, Any]]) -> None:
        """Repeatedly join the closest pair of collinear ends (gap below 18 m) whose gap the ribs confirm."""
        import shapely

        while True:
            best: tuple[int, int, int, int, _Coords] | None = None
            best_gap = 18.0
            for i in range(len(segs)):
                ca = segs[i]["coords"]
                la = shapely.LineString(ca).length
                for j in range(i + 1, len(segs)):
                    cb = segs[j]["coords"]
                    lb = shapely.LineString(cb).length
                    for end_a in (0, -1):
                        pa = ca[end_a]
                        ua = _end_leg_dir(ca, end_a)
                        for end_b in (0, -1):
                            pb = cb[end_b]
                            ub_out = _end_leg_dir(cb, end_b)
                            ub = (-ub_out[0], -ub_out[1])
                            gap_vec = (pb[0] - pa[0], pb[1] - pa[1])
                            gap_d = math.hypot(*gap_vec)
                            if gap_d >= best_gap:
                                continue
                            min_cos = 0.962 if gap_d <= 2.50 else 0.985
                            if ua[0] * ub[0] + ua[1] * ub[1] < min_cos:
                                continue
                            wps: _Coords = []
                            if gap_d > 0.14:
                                ug = (gap_vec[0] / gap_d, gap_vec[1] / gap_d)
                                if ua[0] * ug[0] + ua[1] * ug[1] < min_cos or ub[0] * ug[0] + ub[1] * ug[1] < min_cos:
                                    continue
                                lat_a = abs(-ua[1] * gap_vec[0] + ua[0] * gap_vec[1])
                                lat_b = abs(-ub[1] * gap_vec[0] + ub[0] * gap_vec[1])
                                if max(lat_a, lat_b) > min(0.28, 0.14 + 0.010 * gap_d):
                                    continue
                                ok, wps = self.verify_bridge(pa, pb, la, lb)
                                if not ok:
                                    continue
                            best_gap = gap_d
                            best = (i, j, end_a, end_b, wps)
            if best is None:
                return
            i, j, end_a, end_b, wps = best
            ca, cb = segs[i]["coords"], segs[j]["coords"]
            seq_a = list(reversed(ca)) if end_a == 0 else list(ca)
            seq_b = list(cb) if end_b == 0 else list(reversed(cb))
            la = shapely.LineString(ca).length
            lb = shapely.LineString(cb).length
            w_tot = max(1e-6, la + lb)
            new_seg = {"coords": _simplified([*seq_a, *wps, *seq_b]), "rib": (la * segs[i]["rib"] + lb * segs[j]["rib"]) / w_tot, "prob": (la * segs[i]["prob"] + lb * segs[j]["prob"]) / w_tot}
            segs.pop(j)
            segs.pop(i)
            segs.append(new_seg)

    def extend_ends(self, segs: list[dict[str, Any]]) -> None:
        """Follow weak ribs running along the end leg of every strip of 1.8 m or more, up to 8 m."""
        import shapely

        for seg in segs:
            # Both ends grow the same list; the stored strip is that list simplified, as in the tuned run
            coords = seg["coords"]
            if shapely.LineString(coords).length < 1.8:
                continue
            for end_idx in (0, -1):
                u_out = _end_leg_dir(coords, end_idx)
                nx_w, ny_w = -u_out[1], u_out[0]
                p_start = coords[end_idx]
                last_good: list[float] | None = None
                window: list[int] = []
                step_m = 0.16
                for k_step in range(1, int(8.0 / step_m) + 1):
                    d_m = k_step * step_m
                    wx = p_start[0] + u_out[0] * d_m
                    wy = p_start[1] + u_out[1] * d_m
                    if self._crosses_wall(p_start, [wx, wy]) or not self.ortho.on_floor(wx, wy):
                        break
                    hit, _, best_off = self.ortho.oriented_rib(wx, wy, u_out[0], u_out[1], self.lo_thr * 0.55)
                    window.append(1 if hit else 0)
                    if len(window) >= 6 and (sum(window[-6:]) / 6.0) < 0.50:
                        break
                    if hit:
                        last_good = [wx + nx_w * best_off, wy + ny_w * best_off]
                if last_good is not None and math.hypot(last_good[0] - p_start[0], last_good[1] - p_start[1]) >= 0.35:
                    if end_idx == 0:
                        coords.insert(0, last_good)
                    else:
                        coords.append(last_good)
                    seg["coords"] = _simplified(coords)

    def drop_floating(self, segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Pieces shorter than a spine survive only when their two ends lie within 1.2 m of two different spines."""
        import shapely

        spine = self.cfg.min_spine_length_m
        geoms = [shapely.LineString(s["coords"]) for s in segs]
        kept: list[dict[str, Any]] = []
        for idx, seg in enumerate(segs):
            if geoms[idx].length >= spine:
                kept.append(seg)
                continue
            p0 = shapely.Point(seg["coords"][0])
            p1 = shapely.Point(seg["coords"][-1])
            near_0 = {k for k in range(len(segs)) if k != idx and geoms[k].length >= spine and geoms[k].distance(p0) <= 1.20}
            near_1 = {k for k in range(len(segs)) if k != idx and geoms[k].length >= spine and geoms[k].distance(p1) <= 1.20}
            if near_0 and near_1 and len(near_0 | near_1) >= 2:
                kept.append(seg)
        return kept

    def close_junctions(self, segs: list[dict[str, Any]]) -> None:
        """Extend each end up to 4.6 m onto the first strip it meets at a right angle (an L or T junction)."""
        import shapely

        for i, seg in enumerate(segs):
            coords = seg["coords"]
            for end_idx in (0, -1):
                p_tip = coords[end_idx]
                u_out = _end_leg_dir(coords, end_idx)
                ray = shapely.LineString([p_tip, [p_tip[0] + u_out[0] * 4.6, p_tip[1] + u_out[1] * 4.6]])
                best_hit: list[float] | None = None
                best_d = 4.6
                for j in range(len(segs)):
                    if i == j:
                        continue
                    oc = segs[j]["coords"]
                    u_o0 = _end_leg_dir(oc, 0)
                    u_o1 = _end_leg_dir(oc, -1)
                    ext = shapely.LineString([[oc[0][0] + u_o0[0] * 1.6, oc[0][1] + u_o0[1] * 1.6], *oc, [oc[-1][0] + u_o1[0] * 1.6, oc[-1][1] + u_o1[1] * 1.6]])
                    inter = ray.intersection(ext)
                    if inter.is_empty:
                        continue
                    hit = inter if isinstance(inter, shapely.Point) else next(iter(getattr(inter, "geoms", [])), None)
                    if not isinstance(hit, shapely.Point):
                        continue
                    d_hit = math.hypot(hit.x - p_tip[0], hit.y - p_tip[1])
                    if not 0.04 < d_hit < best_d:
                        continue
                    best_dot = 1.0
                    ext_pts = list(ext.coords)
                    for m in range(len(ext_pts) - 1):
                        sub = shapely.LineString([ext_pts[m], ext_pts[m + 1]])
                        if sub.distance(hit) < 0.08 and sub.length > 1e-4:
                            ux_o = (ext_pts[m + 1][0] - ext_pts[m][0]) / sub.length
                            uy_o = (ext_pts[m + 1][1] - ext_pts[m][1]) / sub.length
                            best_dot = min(best_dot, abs(u_out[0] * ux_o + u_out[1] * uy_o))
                    if best_dot <= 0.35 and not self._crosses_wall(p_tip, [hit.x, hit.y]) and self.ortho.on_floor(hit.x, hit.y):
                        best_d = d_hit
                        best_hit = [float(hit.x), float(hit.y)]
                if best_hit is not None:
                    if end_idx == 0:
                        coords.insert(0, best_hit)
                    else:
                        coords.append(best_hit)

    def dedup(self, segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Longest first, drop a strip lying mostly (80 %) within 0.22 m of a kept one, and strips under 0.85 m."""
        import shapely

        segs = sorted(segs, key=lambda s: shapely.LineString(s["coords"]).length, reverse=True)
        kept: list[dict[str, Any]] = []
        buffers: list[BaseGeometry] = []
        for seg in segs:
            ln = shapely.LineString(seg["coords"]).simplify(0.06, preserve_topology=False)
            if ln.is_empty or ln.length < 0.85:
                continue
            if any(buf.covers(ln) or ln.intersection(buf).length > 0.80 * ln.length for buf in buffers):
                continue
            seg["coords"] = [[float(x), float(y)] for x, y in ln.coords]
            kept.append(seg)
            buffers.append(ln.buffer(0.22))
        return kept

    def backbone(self, segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep groups of strips (within 0.70 m of each other) long or wide enough to guide."""
        import shapely

        n = len(segs)
        geoms = [shapely.LineString(s["coords"]) for s in segs]
        comp = [-1] * n
        kept: list[dict[str, Any]] = []
        cid = 0
        for i in range(n):
            if comp[i] != -1:
                continue
            queue = [i]
            comp[i] = cid
            members = [i]
            while queue:
                u = queue.pop()
                for v in range(n):
                    if comp[v] == -1 and geoms[u].distance(geoms[v]) <= 0.70:
                        comp[v] = cid
                        queue.append(v)
                        members.append(v)
            cid += 1
            bx0, by0, bx1, by1 = shapely.union_all([geoms[m] for m in members]).bounds
            if sum(geoms[m].length for m in members) >= self.cfg.min_backbone_length_m or math.hypot(bx1 - bx0, by1 - by0) >= self.cfg.min_backbone_span_m:
                kept.extend(segs[m] for m in members)
        return kept


def extract_tactile_polylines(
    rgb_ortho: np.ndarray,
    valid_floor: np.ndarray,
    *,
    x_min: float = 0.0,
    y_max: float | None = None,
    config: TactileConfig | None = None,
    wall_segments: Sequence[WallSegment2D] = (),
    semantic_scorer: SemanticPatchScorer | None = None,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> list[TactilePolyline]:
    """Tactile guidance strips on ``rgb_ortho`` (2 cm/px, column 0 at ``x_min``, row 0 at ``y_max``), searched only on ``valid_floor``, never crossing a wall.

    Without ``semantic_scorer`` every piece the rib response finds counts as tactile paving.
    """
    _require_deps()
    import cv2
    import shapely
    from skimage.morphology import remove_small_objects, skeletonize

    cfg = config or TactileConfig()
    if not math.isclose(cfg.pixel_m, PIXEL_M):
        raise ValueError(f"the rib filters are tuned for {PIXEL_M} m pixels, the orthomosaic has {cfg.pixel_m} m: render it at {PIXEL_M} m")
    rgb = np.ascontiguousarray(rgb_ortho, dtype=np.uint8)
    valid = np.asarray(valid_floor, dtype=bool)
    h, w, _ = rgb.shape
    res = cfg.pixel_m
    top_y = float(h * res) if y_max is None else float(y_max)

    resp, ang = compute_tactile_rib_response(rgb, valid, device=device)
    nz = resp[resp > 0]
    if len(nz) == 0:
        return []
    # Probed on the tuned scan: grout seams peak at 0.33 and empty dark-band gaps at 0.39, true strips at 0.60-5.25
    hi_thr = max(0.45, min(0.62, float(np.percentile(nz, 99)) * 0.85))
    lo_thr = max(0.22, hi_thr * 0.45)
    if log is not None:
        log(f"  rib response thresholds hi={hi_thr:.3f} lo={lo_thr:.3f}")

    seed = cv2.morphologyEx((resp >= hi_thr).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    cand = cv2.morphologyEx((resp >= lo_thr).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
    cand &= valid
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    clean = np.zeros((h, w), dtype=bool)
    for lbl in range(1, num_lbl):
        span_m = math.hypot(int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])) * res
        if span_m < 0.60 or int(stats[lbl, cv2.CC_STAT_AREA]) < 45:
            continue
        comp = labels == lbl
        if np.any(seed & comp):
            clean |= comp
    clean = remove_small_objects(clean, max_size=44)
    chains = _trace_skeleton_polylines(skeletonize(clean), min_spur_px=20, min_component_span_px=30)

    ortho = _Ortho(resp, ang, valid, x_min, top_y, res)
    oriented = _split_by_rib_orientation(chains, ortho, cfg.min_rib_alignment_cos)
    if log is not None:
        log(f"  {len(chains)} skeleton chains, {len(oriented)} along the ribs")
    scored = _score_polylines(rgb, oriented, ortho, semantic_scorer)

    segs: list[dict[str, Any]] = []
    for item in scored:
        if item["mean_rib"] < cfg.min_mean_rib_score:
            continue
        strong = item["mean_rib"] >= hi_thr * 1.10 or item["max_rib"] >= hi_thr * 1.85
        if not strong and item["prob"] < cfg.min_semantic_prob:
            continue
        line = shapely.LineString(item["coords"]).simplify(0.06, preserve_topology=False)
        if line.is_empty or line.length < 0.58:
            continue
        coords = [[float(x), float(y)] for x, y in line.coords]
        if len(coords) >= 2:
            segs.append({"coords": coords, "rib": item["mean_rib"], "prob": item["prob"]})

    wall_lines = [shapely.LineString([a, b]) for a, b in wall_segments]
    walls = shapely.union_all(wall_lines).buffer(cfg.wall_buffer_m) if wall_lines else shapely.GeometryCollection()
    linker = _Linker(ortho, walls, lo_thr, cfg)
    linker.bridge_collinear(segs)
    linker.extend_ends(segs)
    segs = linker.drop_floating(segs)
    linker.close_junctions(segs)
    segs = linker.backbone(linker.dedup(segs))

    rows = []
    for seg in segs:
        line = shapely.LineString(seg["coords"])
        path = [(round(float(x), 3), round(float(y), 3)) for x, y in line.coords]
        rows.append((path, round(float(line.length), 3), round(float(seg["rib"]), 4), round(float(seg["prob"]), 4)))
    rows.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    return [TactilePolyline(name=f"tactile_guidance_{i:03d}", path=path, width=cfg.strip_width_m, length_m=length, mean_rib_score=rib, semantic_prob=prob) for i, (path, length, rib, prob) in enumerate(rows, start=1)]
