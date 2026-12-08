"""The Gaussians of a splat bundle in the bundle frame (with optional DC spherical-harmonics RGB)."""

from __future__ import annotations

from pathlib import Path

import attrs
import numpy as np
from pxr import Usd, UsdGeom, UsdVol

from arena_assets.impl import collider
from arena_assets.impl.collider import ColliderError
from arena_assets.impl.splat import particle_fields

SH_C0 = 0.28209479177387814


@attrs.frozen
class GaussianSet:
    means: np.ndarray
    """N x 3 centers in meters."""
    covariances: np.ndarray
    """N x 3 x 3."""
    opacities: np.ndarray
    """N values in [0, 1]."""
    rgbs: np.ndarray | None = None
    """Optional N x 3 DC RGB colors in [0, 1] decoded from UsdVol.ParticleFieldSphericalHarmonicsAttributeAPI."""

    def __len__(self) -> int:
        return len(self.means)

    def subset(self, keep: np.ndarray) -> GaussianSet:
        sub_rgb = self.rgbs[keep] if self.rgbs is not None else None
        return GaussianSet(self.means[keep], self.covariances[keep], self.opacities[keep], sub_rgb)

    def transformed(self, linear: np.ndarray, shift: np.ndarray) -> GaussianSet:
        """Apply rigid/affine transform (linear 3x3, shift 3) to means and covariances."""
        new_means = self.means @ linear.T + shift
        new_covs = linear @ self.covariances @ linear.T
        return GaussianSet(new_means, new_covs, self.opacities, self.rgbs)


def rotations(quaternions: np.ndarray) -> np.ndarray:
    """Rotation matrices from (x, y, z, w) quaternions, the order numpy sees in a USD quaternion array."""
    q = np.asarray(quaternions, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(norm > 1e-12, q / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    mat = np.empty((len(q), 3, 3), dtype=np.float64)
    mat[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    mat[:, 0, 1] = 2.0 * (xy - wz)
    mat[:, 0, 2] = 2.0 * (xz + wy)
    mat[:, 1, 0] = 2.0 * (xy + wz)
    mat[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    mat[:, 1, 2] = 2.0 * (yz - wx)
    mat[:, 2, 0] = 2.0 * (xz - wy)
    mat[:, 2, 1] = 2.0 * (yz + wx)
    mat[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return mat


def load(bundle: Path, name: str, *, with_rgb: bool = True) -> GaussianSet:
    """Every ParticleField of the wrapper 'arena-assets splat' wrote, registration applied."""
    for path in collider.usd_models(bundle, name):
        stage = Usd.Stage.Open(str(path))
        fields = [field for prim in particle_fields(stage) if (field := _read_field(prim, with_rgb=with_rgb)) is not None]
        if fields:
            rgb_list = [field.rgbs for field in fields if field.rgbs is not None]
            merged_rgb = np.concatenate(rgb_list) if len(rgb_list) == len(fields) else None
            return GaussianSet(
                means=np.concatenate([field.means for field in fields]),
                covariances=np.concatenate([field.covariances for field in fields]),
                opacities=np.concatenate([field.opacities for field in fields]),
                rgbs=merged_rgb,
            )
    raise ColliderError(f"{bundle} holds no {name}.usda (or .usd, .usdc, .usdz) with ParticleField prims to build a collider from")


def _values(full: Usd.Attribute, half: Usd.Attribute, dtype: type = np.float64) -> np.ndarray | None:
    """The full precision values, else the half precision ones, None when neither is authored."""
    for attribute in (full, half):
        value = attribute.Get() if attribute.IsValid() else None
        if value is not None and len(value):
            return np.asarray(value, dtype)
    return None


def _read_sh_rgb(prim: Usd.Prim, count: int) -> np.ndarray | None:
    sh_api = UsdVol.ParticleFieldSphericalHarmonicsAttributeAPI(prim)
    coefs = _values(
        sh_api.GetRadianceSphericalHarmonicsCoefficientsAttr(),
        sh_api.GetRadianceSphericalHarmonicsCoefficientshAttr(),
        dtype=np.float32,
    )
    if coefs is None or len(coefs) < count or len(coefs) % count != 0:
        return None
    stride = len(coefs) // count
    sh0 = coefs[0::stride]
    return np.clip(0.5 + SH_C0 * sh0, 0.0, 1.0).astype(np.float32)


def _read_field(prim: Usd.Prim, *, with_rgb: bool = True) -> GaussianSet | None:
    position = UsdVol.ParticleFieldPositionAttributeAPI(prim)
    positions = _values(position.GetPositionsAttr(), position.GetPositionshAttr(), dtype=np.float32)
    if positions is None:
        return None
    count = len(positions)
    orientation = UsdVol.ParticleFieldOrientationAttributeAPI(prim)
    quaternions = _values(orientation.GetOrientationsAttr(), orientation.GetOrientationshAttr(), dtype=np.float32)
    scale = UsdVol.ParticleFieldScaleAttributeAPI(prim)
    scales = _values(scale.GetScalesAttr(), scale.GetScaleshAttr(), dtype=np.float32)
    opacity = UsdVol.ParticleFieldOpacityAttributeAPI(prim)
    opacities = _values(opacity.GetOpacitiesAttr(), opacity.GetOpacitieshAttr(), dtype=np.float32)
    rgbs = _read_sh_rgb(prim, count) if with_rgb else None

    to_bundle = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float32).T
    linear, shift = to_bundle[:3, :3], to_bundle[:3, 3]
    turn = rotations(quaternions).astype(np.float32) if quaternions is not None else np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
    lengths = scales if scales is not None else np.ones((count, 3), dtype=np.float32)
    sphere_to_ellipsoid = linear @ turn * lengths[:, None, :]
    return GaussianSet(
        means=positions @ linear.T + shift,
        covariances=sphere_to_ellipsoid @ sphere_to_ellipsoid.transpose(0, 2, 1),
        opacities=opacities if opacities is not None else np.ones(count, dtype=np.float32),
        rgbs=rgbs,
    )
