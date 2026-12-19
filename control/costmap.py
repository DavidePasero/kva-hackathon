"""Nav2-style layered costmap on a 3D voxel grid: static racks + inflation (lidar layer added later).

Costs are in [0, 1]: LETHAL inside the inscribed radius of any obstacle, then exponential decay
`0.99*exp(-k*(d - r_ins))` out to `r_infl`, else 0. Layers store DISTANCE fields, so the inscribed
radius (which grows with the estimator's uncertainty) is applied at lookup time.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from control.attitude import quat_to_mat
from control.config import ControllerConfig
from control.types import Box, LidarScan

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
        # lidar obstacle layer: timestamp of the last hit per voxel (-inf = clear)
        self.lidar_time = np.full(self.shape, -np.inf)
        self.clear_time = np.full(self.shape, -np.inf)    # last time a ray passed through (observed free)
        self._lidar_occ = np.zeros(self.shape, bool)
        self.dist = self.static_dist.copy()              # min over layers, what lookups use
        self.max_range = 4.0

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
        return self._interp(self.dist, np.asarray(points, float))

    # -- lidar obstacle layer ---------------------------------------------------------------------
    def _voxel_of(self, pts: np.ndarray):
        idx = np.floor((pts - self.origin) / self.cfg.voxel).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=-1)
        return idx[ok]

    def lidar_occupied(self, t: float) -> np.ndarray:
        return self.lidar_time >= t - self.cfg.decay_s

    def update_lidar(self, scan: LidarScan, p: np.ndarray, quat: np.ndarray, t: float) -> np.ndarray:
        """Mark every hit (people and boxes alike), clear the voxels each ray passes, expire old marks.

        Returns (hit points (world frame) that were marked, moved-into flags): a hit is "moved into" when
        its voxel was observed free (a ray passed through it) within the last second — evidence that the
        obstacle moved there, which a static surface never gives (rays stop at it)."""
        c = self.cfg
        dirs = scan.directions_body @ quat_to_mat(quat).T
        ranges = np.where(scan.ranges < 0, self.max_range, scan.ranges)
        hit = scan.ranges >= 0
        step = c.voxel / 2
        clear = []
        for d, r in zip(dirs, ranges):
            n = int(max(r - c.voxel, 0.0) / step)
            if n:
                clear.append(p + d * (np.arange(1, n + 1) * step)[:, None])
        if clear:
            idx = self._voxel_of(np.concatenate(clear))
            self.lidar_time[idx[:, 0], idx[:, 1], idx[:, 2]] = -np.inf
            self.clear_time[idx[:, 0], idx[:, 1], idx[:, 2]] = t
        pts = p + dirs[hit] * ranges[hit, None]
        keep = (pts[:, 2] >= 0.05) & (pts[:, 2] <= self.z_max)
        pts = pts[keep]
        moved = np.zeros(0, bool)
        if len(pts):
            pts = pts[self._interp(self.static_dist, pts) > c.voxel]   # rack faces are already in the static layer
            raw = np.floor((pts - self.origin) / c.voxel).astype(np.int64)
            ok = np.all((raw >= 0) & (raw < np.array(self.shape)), axis=-1)
            pts, raw = pts[ok], raw[ok]
            moved = self.clear_time[raw[:, 0], raw[:, 1], raw[:, 2]] >= t - 1.0
            self.lidar_time[raw[:, 0], raw[:, 1], raw[:, 2]] = t
        occ = self.lidar_occupied(t)
        if not np.array_equal(occ, self._lidar_occ):
            self._lidar_occ = occ
            self._rebuild(p)
        return pts, moved

    def _rebuild(self, p: np.ndarray) -> None:
        """Lidar distance field inside a window around the drone, combined with the static layer."""
        c = self.cfg
        self.dist = self.static_dist.copy()
        if not self._lidar_occ.any():
            return
        half = int(np.ceil(c.window / 2 / c.voxel))
        ctr = np.floor((p - self.origin) / c.voxel).astype(int)
        x0, x1 = max(ctr[0] - half, 0), min(ctr[0] + half, self.shape[0])
        y0, y1 = max(ctr[1] - half, 0), min(ctr[1] + half, self.shape[1])
        if x0 >= x1 or y0 >= y1:
            return
        sub = _distance_field(self._lidar_occ[x0:x1, y0:y1, :], c.voxel)
        self.dist[x0:x1, y0:y1, :] = np.minimum(self.dist[x0:x1, y0:y1, :], sub)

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
