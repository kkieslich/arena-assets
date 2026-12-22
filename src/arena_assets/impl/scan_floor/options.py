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
    """A collider surface from this height over the local floor up is a face in the way. Below it, within ``fillet`` of
    a face: the floor rounded up at the face's foot. Elsewhere a low surface is a step, a curb or clutter, not floor (m)."""
    fillet: float = 0.15
    """How far from a face the smoothed collider rounds the floor up into it (m)."""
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

    step_cell: float = 0.05
    """Edge of a cell of the floor height measured on the splat (m)."""
    splat_opacity: float = 0.5
    """Only splat Gaussians at least this opaque measure the floor height."""
    splat_thin: float = 0.01
    """Only splat Gaussians at most this thick (standard deviation, m) and level (``min_up_cos``) measure it."""
    step_window: float = 0.2
    """A floor height change over ``max_lip`` within this distance is a step (m)."""
    slope_window: float = 0.6
    """A floor slope steeper than ``ramp_slope`` measured over this distance is a slope to look at (m)."""
    ramp_slope: float = 1.0 / 12.0
    """A flight no steeper than this is a ramp and stays floor; a steeper one is closed to robots."""
    step_max_rise: float = 0.6
    """A flight climbs at most this: more is another level, which the world's stairs and escalators join (m)."""
    flight_gap: float = 0.6
    """Changes this close along the same axis are one flight (m)."""
    step_run: float = 0.6
    """A riser shorter than this across its axis is left out: clutter, not a step (m)."""
    riser_cover: float = 0.8
    """A riser covers at least this share of its extent across its axis, and the floor climbs the same way over at
    least this share of it."""
    edge_clear: float = 0.1
    """Only height changes this far inside the floor are risers: at the floor's edge the splat shows the foot of a
    face (m)."""
    step_min_length: float = 0.2
    """A flight is at least this long, so a single riser closes a strip robots cannot slip across (m)."""
    plateau: float = 0.5
    """A flight joins two floors that each go on at least this far beyond it, at their own height: the median measured
    height there sets its base and rise (m)."""
    plateau_share: float = 0.6
    """The rise between those floors is at least this share of the height change along the flight: a bump with the
    same floor on both sides is no flight."""
    ground_share: float = 0.5
    """The collider climbs at least this share of a flight's rise between those floors too: the splat's flat Gaussians
    there lie on the floor, not on a bench or a sill."""
    side_snap: float = 0.8
    """A flight whose side ends this close to the floor's edge runs to it (m)."""

    def cells(self, metres: float) -> float:
        return metres / self.resolution
