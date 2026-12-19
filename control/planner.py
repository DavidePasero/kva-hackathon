"""Global route planning over the public warehouse layout (racks run along +x; aisles between them).

Graph nodes are the two entrance points of every aisle (0.5 m beyond the rack ends, aisle centre,
cruise height); edges run through aisles and along the end corridors. Start and goal connect to
every node in 2D line of sight of the (inflated) rack footprints. Dijkstra via scipy.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from control.config import ControllerConfig

ENTRANCE_OFFSET = 0.5


class AislePlanner:
    def __init__(self, layout: dict, cfg: ControllerConfig):
        self.cfg = cfg
        self.aisles = layout.get("aisles", [])
        racks = layout.get("racks", [])
        r = cfg.radius + 0.05
        self.rects = [(rk["x_range"][0] - r, rk["x_range"][1] + r,
                       rk["center_y"] - rk["depth"] / 2 - r, rk["center_y"] + rk["depth"] / 2 + r) for rk in racks]
        if racks:
            self.x0 = min(rk["x_range"][0] for rk in racks)
            self.x1 = max(rk["x_range"][1] for rk in racks)
        else:
            self.x0 = self.x1 = 0.0
        nodes = []
        for a in self.aisles:                                   # node 2a = west, 2a+1 = east
            nodes.append([self.x0 - ENTRANCE_OFFSET, a["center_y"], cfg.cruise_z])
            nodes.append([self.x1 + ENTRANCE_OFFSET, a["center_y"], cfg.cruise_z])
        self.nodes = np.array(nodes, float).reshape(-1, 3)

    # -- geometry -------------------------------------------------------------------------------
    def line_of_sight(self, a: np.ndarray, b: np.ndarray) -> bool:
        n = max(2, int(np.linalg.norm(b[:2] - a[:2]) / 0.05) + 1)
        for s in np.linspace(0.0, 1.0, n):
            x, y = a[:2] + s * (b[:2] - a[:2])
            if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in self.rects):
                return False
        return True

    def aisle_of(self, p: np.ndarray) -> int | None:
        for i, a in enumerate(self.aisles):
            if self.x0 < p[0] < self.x1 and abs(p[1] - a["center_y"]) < a["width"] / 2:
                return i
        return None

    def aisle_goal(self, aisle_id: int, end: str, from_pos: np.ndarray) -> tuple[np.ndarray, float]:
        west, east = self.nodes[2 * aisle_id].copy(), self.nodes[2 * aisle_id + 1].copy()
        d_w, d_e = np.linalg.norm(west - from_pos), np.linalg.norm(east - from_pos)
        pick_west = (d_w <= d_e) == (end == "near")
        return (west, 0.0) if pick_west else (east, float(np.pi))

    def _crossing_cost(self, a: np.ndarray, b: np.ndarray, aisle_cost: dict[int, float]) -> float:
        if not aisle_cost:
            return 0.0
        n = max(2, int(np.linalg.norm(b[:2] - a[:2]) / 0.1) + 1)
        hit = {self.aisle_of(a + s * (b - a)) for s in np.linspace(0.0, 1.0, n)}
        return max((aisle_cost.get(i, 0.0) for i in hit if i is not None), default=0.0)

    # -- search ---------------------------------------------------------------------------------
    def plan(self, start: np.ndarray, goal: np.ndarray, aisle_cost: dict[int, float] | None = None) -> np.ndarray:
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        aisle_cost = aisle_cost or {}
        pts = np.vstack([self.nodes, start, goal])
        n, s_i, g_i = len(pts), len(pts) - 2, len(pts) - 1
        W = np.zeros((n, n))

        def link(i, j, factor=None):
            if factor is None:                                  # pay for any costed aisle the edge crosses
                factor = 1.0 + self._crossing_cost(pts[i], pts[j], aisle_cost)
            W[i, j] = W[j, i] = np.linalg.norm(pts[i] - pts[j]) * factor

        na = len(self.aisles)
        for a in range(na):
            link(2 * a, 2 * a + 1, 1.0 + aisle_cost.get(a, 0.0))
            if a + 1 < na:
                link(2 * a, 2 * a + 2)
                link(2 * a + 1, 2 * a + 3)
        for k in range(2 * na):
            for end in (s_i, g_i):
                if self.line_of_sight(pts[end], pts[k]):
                    link(end, k)
        if self.line_of_sight(start, goal):
            link(s_i, g_i)
        dist, pred = dijkstra(csr_matrix(W), indices=s_i, return_predecessors=True)
        if not np.isfinite(dist[g_i]):
            return np.array([start, goal])                     # no route known: let MPPI/brake handle it
        route, k = [g_i], g_i
        while k != s_i:
            k = pred[k]
            route.append(k)
        return pts[route[::-1]]


class Reference:
    """Polyline reference with monotonic progress; `window` gives the MPPI reference from here on."""

    def __init__(self, path: np.ndarray, speed: float):
        self.path = np.asarray(path, float)
        seg = np.diff(self.path, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])
        self.speed = speed
        self.s = 0.0

    def point_at(self, s: np.ndarray) -> np.ndarray:
        s = np.clip(s, 0.0, self.length)
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1)
        f = np.where(self.seg_len[i] > 0, (s - self.cum[i]) / np.maximum(self.seg_len[i], 1e-12), 0.0)
        return self.path[i] + f[:, None] * (self.path[i + 1] - self.path[i])

    def _project(self, p: np.ndarray) -> float:
        best, best_d = self.s, np.inf
        for i in range(len(self.seg_len)):
            if self.cum[i + 1] < self.s - 1e-9:
                continue
            a, b = self.path[i], self.path[i + 1]
            L = self.seg_len[i]
            f = 0.0 if L == 0 else float(np.clip(np.dot(p - a, b - a) / (L * L), 0.0, 1.0))
            d = np.linalg.norm(a + f * (b - a) - p)
            if d < best_d:
                best_d, best = d, self.cum[i] + f * L
        return best

    def window(self, p_now: np.ndarray, n: int, dt: float) -> tuple[np.ndarray, bool]:
        self.s = max(self.s, self._project(np.asarray(p_now, float)))
        s = self.s + np.arange(n + 1) * dt * self.speed
        pts = self.point_at(s)
        pts[0] = self.point_at(np.array([self.s]))[0]
        return pts, self.s >= self.length - 0.05
