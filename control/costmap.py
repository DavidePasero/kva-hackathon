"""Nav2-style layered costmap on a 3D voxel grid: static racks + inflation (lidar layer added later).

Costs are in [0, 1]: LETHAL inside the inscribed radius of any obstacle, then exponential decay
`0.99*exp(-k*(d - r_ins))` out to `r_infl`, else 0. Layers store DISTANCE fields, so the inscribed
radius (which grows with the estimator's uncertainty) is applied at lookup time.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from control.config import ControllerConfig
from control.types import Box

LETHAL = 1.0
FAR = 100.0     # distance used where no obstacle exists (beyond any inflation)


def cost_from_distance(d: np.ndarray, r_ins: float, k: float, r_infl: float) -> np.ndarray:
    d = np.asarray(d, float)
    c = np.where(d <= r_infl, 0.99 * np.exp(-k * (d - r_ins)), 0.0)
    return np.where(d <= r_ins, LETHAL, c)


def _distance_field(occupied: np.ndarray, voxel: float) -> np.ndarray:
    if not occupied.any():
        return np.full(occupied.shape, FAR, np.float32)
    d = distance_transform_edt(~occupied) * voxel - voxel / 2
    return np.where(occupied, 0.0, np.minimum(np.maximum(d, 0.0), FAR)).astype(np.float32)


class Costmap:
    def __init__(self, layout: dict, cfg: ControllerConfig):
        self.cfg = cfg
        b = layout["bounds"]
        self.z_max = float(b["z"][1])
        self.band = (cfg.z_min, self.z_max - cfg.z_top_clearance)
        self.origin = np.array([b["x"][0], b["y"][0], 0.0])
        extent = np.array([b["x"][1] - b["x"][0], b["y"][1] - b["y"][0], self.z_max])
        self.shape = tuple(int(n) for n in np.ceil(extent / cfg.voxel))
        self.rack_boxes = [
            Box(np.array([r["x_range"][0], r["center_y"] - r["depth"] / 2, 0.0]),
                np.array([r["x_range"][1], r["center_y"] + r["depth"] / 2, r["height"]]))
            for r in layout.get("racks", [])
        ]
        centres = self.voxel_centres()
        occ = np.zeros(self.shape, bool)
        for box in self.rack_boxes:
            occ |= box.contains(centres)
        self.static_dist = _distance_field(occ, cfg.voxel)

    def voxel_centres(self) -> np.ndarray:
        axes = [self.origin[i] + (np.arange(n) + 0.5) * self.cfg.voxel for i, n in enumerate(self.shape)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def inside(self, points: np.ndarray) -> np.ndarray:
        """True where a point is within the xy bounds and the altitude band."""
        lo = np.array([self.origin[0], self.origin[1], self.band[0]])
        hi = np.array([self.origin[0] + self.shape[0] * self.cfg.voxel,
                       self.origin[1] + self.shape[1] * self.cfg.voxel, self.band[1]])
        return np.all((points >= lo) & (points <= hi), axis=-1)

    def _interp(self, field: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Trilinear interpolation of a field sampled at voxel centres (continuous, no half-voxel snapping)."""
        g = (points.reshape(-1, 3) - self.origin) / self.cfg.voxel - 0.5
        out = map_coordinates(field, g.T, order=1, mode="nearest")
        return out.reshape(points.shape[:-1])

    def distance(self, points: np.ndarray) -> np.ndarray:
        return self._interp(self.static_dist, np.asarray(points, float))

    def cost(self, points: np.ndarray, r_ins: float) -> np.ndarray:
        # Interpolate DISTANCE, then map to cost: interpolating a cost field would shave the lethal
        # boundary (values just under 1.0 between a lethal and a free voxel).
        points = np.asarray(points, float)
        c = cost_from_distance(self.distance(points), r_ins, self.cfg.k_infl, self.cfg.r_infl)
        return np.where(self.inside(points), c, LETHAL)

    def nearest_free(self, p: np.ndarray, r_ins: float) -> np.ndarray:
        centres = self.voxel_centres().reshape(-1, 3)
        free = self.cost(centres, r_ins) < 0.5
        cand = centres[free]
        return cand[np.argmin(np.linalg.norm(cand - np.asarray(p, float), axis=1))].copy()
