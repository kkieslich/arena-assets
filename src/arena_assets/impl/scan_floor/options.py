"""Settings of the scan floor fix."""

from __future__ import annotations

import math

import attrs


@attrs.frozen
class FloorOptions:
    """How the walkable floor of a scanned level is measured against its collider and grown to the faces."""

    resolution: float = 0.025
    """Edge of a raster cell (m)."""
    band: float = 0.6
    """Only cells this close to the old floor outline are measured (m)."""

    min_up_cos: float = math.cos(math.radians(25.0))
    """A collider surface whose normal is within this of up is floor."""
    prior_cell: float = 0.5
    """Block size of the coarse floor height that picks the floor layer in each cell (m)."""
    prior_quantile: float = 0.2
    """Quantile of the floor samples of a block taken as its coarse floor height."""
    prior_reach: float = 0.35
    """A floor sample farther than this above or below the coarse height belongs to another layer (m)."""

    face_low: float = 0.25
    """A collider surface from this height over the local floor up is a face in the way. Below it: the floor rounded up
    at a face's foot (a smoothed collider has a fillet of 0.1-0.15 m there) and low clutter. A step or a curb shows as a
    jump in the floor height instead (m)."""
    high: float = 1.8
    """Top of the walking height band (m)."""
    max_lip: float = 0.05
    """A floor height jump between neighbouring cells above this is a step edge or a drop, not walkable floor (m)."""

    grow: float = 0.15
    """The floor grows this far everywhere it is walkable (m)."""
    reach: float = 0.30
    """It grows up to this far where a face stands within that distance, and then ends at the face (m)."""
    post_area: float = 0.05
    """Gaps under this area that growth closes round (posts, face bumps at the old outline) become floor (m^2)."""
    simplify: float = 0.03
    """Tolerance of the grown outlines (m)."""

    def cells(self, metres: float) -> float:
        return metres / self.resolution
