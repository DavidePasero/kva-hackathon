"""Fixed-rate NPC policies. No MuJoCo, camera, drone state or physics dependency."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


INTENTIONS = ("forward", "reverse", "cross_aisle", "approach_shelf", "stationary",
              "raise_forks", "lower_forks", "inspect_shelf", "depart")
TICK = 0.02
REST_HEIGHT = 0.12


@dataclass
class _Actor:
    meta: dict
    xy: np.ndarray
    yaw: float
    speed: float
    node: str
    goal: str
    path: deque
    intent: str = "stationary"
    lift: float = 0.
    lift_rate: float = 0.
    omega: float = 0.
    phase: str = "travel"
    side: int = 1
    wait: float = 0.0
    blocked: float = 0.0
    velocity: np.ndarray | None = None


class TrafficPolicy:
    """Shared 50 Hz policy with a deterministic clock for arbitrary caller rates."""

    def __init__(self, semantic_map, episode_seed=None):
        self.aisles = semantic_map["aisles"]
        self.shelves = [f"aisle_{a['id']}_mid" for a in self.aisles]
        self.meta = semantic_map["traffic"]
        nav = semantic_map["navigation"]
        self.nodes = {p["id"]: np.asarray(p["position"][:2], dtype=float) for p in nav["landmarks"] if p["id"] != "home"}
        self.graph = {name: [] for name in self.nodes}
        for a, b in nav["edges"]:
            if a in self.nodes and b in self.nodes:
                self.graph[a].append(b)
                self.graph[b].append(a)
        self.reset(self.meta["episode_seed_default"] if episode_seed is None else episode_seed)

    def _route(self, start, target):
        queue = deque([(start, [])]); visited = {start}
        while queue:
            node, path = queue.popleft()
            if node == target:
                return deque(path)
            # Random tie-breaking creates route diversity at equal-length intersections.
            for i in self.rng.permutation(len(self.graph[node])):
                neighbour = self.graph[node][int(i)]
                if neighbour not in visited:
                    visited.add(neighbour); queue.append((neighbour, path + [neighbour]))
        raise RuntimeError(f"disconnected route {start} -> {target}")

    def _new_goal(self, actor, *, changed=False):
        docks = ["receiving", "dispatch"]
        choices = self.shelves
        if changed:
            choices = self.shelves + docks
        elif actor.node in self.shelves and actor.phase == "return":
            if actor.meta["kind"] == "forklift" or self.rng.random() < 0.4:
                choices = docks
        options = [n for n in choices if n != actor.node and (not changed or n != actor.goal)]
        if not options:
            options = [n for n in docks if n != actor.node]
        actor.goal = str(self.rng.choice(options))
        actor.path = self._route(actor.node, actor.goal)
        actor.side = int(self.rng.choice([-1, 1]))
        actor.speed = float(self.rng.uniform(*actor.meta["speed_range"]))
        actor.wait = float(self.rng.uniform(0.1, 0.8))
        actor.phase = "travel"
        actor.blocked = 0.

    def reset(self, episode_seed):
        self.rng = np.random.default_rng([int(episode_seed), 3])
        self.time = 0.
        self._clock_error = 0.
        self.ticks = 0
        self.actors = []
        for meta in self.meta["agents"]:
            node = meta["spawn"]
            actor = _Actor(meta, self.nodes[node].copy(), meta["initial_yaw"], 0.,
                           node, node, deque(), velocity=np.zeros(2),
                           lift=REST_HEIGHT if meta["kind"] == "forklift" else 0.)
            self._new_goal(actor)
            if meta["kind"] == "forklift":
                # First job is local to the spawn aisle. Subsequent jobs are stochastic.
                actor.goal = min(self.shelves, key=lambda n: math.dist(self.nodes[n], actor.xy))
                actor.path = self._route(actor.node, actor.goal)
            self.actors.append(actor)

    def _is_clear(self, actor, candidate):
        # Continuous segment-to-current-position check, conservative circular envelopes.
        delta = candidate - actor.xy
        denom = float(delta @ delta)
        for other in self.actors:
            if other is actor:
                continue
            t = np.clip(float((other.xy - actor.xy) @ delta) / denom, 0, 1) if denom else 0.0
            gap = np.linalg.norm(actor.xy + t * delta - other.xy)
            if gap < actor.meta["radius"] + other.meta["radius"] + 0.08:
                return False
        return True

    def _tick(self, a):
        worker = a.meta["kind"] == "worker"
        a.velocity[:] = 0
        a.omega = a.lift_rate = 0.
        if a.wait > 0:
            a.wait -= TICK
            a.intent = "inspect_shelf" if a.phase == "inspect" else "stationary"
            return
        if a.phase in ("raise_forks", "lower_forks"):
            a.intent = a.phase
            target = 1.05 if a.phase == "raise_forks" else REST_HEIGHT
            delta = max(-0.4*TICK, min(0.4*TICK, target - a.lift))
            a.lift_rate = delta / TICK
            a.lift += delta
            if abs(a.lift - target) < 1e-8:
                a.phase = "lower_forks" if a.phase == "raise_forks" else "return"
                a.wait = float(self.rng.uniform(0.3, 0.9))
            return
        if a.phase == "inspect":
            a.phase = "return"
        if a.phase == "travel" and not a.path:
            if a.node in self.shelves and a.node == a.goal:
                a.phase = "approach"
            else:
                self._new_goal(a)
                a.intent = "stationary"
                return
        if a.phase == "approach":
            aisle = self.aisles[self.shelves.index(a.node)]
            offset = aisle["width"]/2 - a.meta["radius"] - 0.08
            target = self.nodes[a.node] + [0., a.side * offset]
            a.intent = "approach_shelf"
        elif a.phase == "return":
            target = self.nodes[a.node]
            a.intent = "depart" if worker else "reverse"
        else:
            target = self.nodes[a.path[0]]
            a.intent = "cross_aisle" if abs(target[1] - a.xy[1]) > 1e-8 else "forward"

        delta = target - a.xy
        distance = math.hypot(*delta)
        if distance > 1e-8:
            desired = math.atan2(delta[1], delta[0])
            if a.intent == "reverse":
                desired += math.pi
            error = (desired - a.yaw + math.pi) % (2 * math.pi) - math.pi
            turn = (2.8 if worker else 1.3) * TICK
            change = max(-turn, min(turn, error))
            a.yaw = (a.yaw + change + math.pi) % (2 * math.pi) - math.pi
            a.omega = change / TICK
            if abs(error) > turn:
                return
            speed = a.speed if a.phase == "travel" else a.speed * 0.65
            candidate = a.xy + delta * min(1., speed * TICK / distance)
            if not self._is_clear(a, candidate):
                a.intent = "stationary"
                a.blocked += TICK
                if a.blocked > (1.2 if worker else 5.5) and a.phase == "travel":
                    if math.dist(self.nodes[a.node], a.xy) > 0.05:
                        a.path = deque([a.node])
                        a.goal = a.node
                        a.blocked = 0.
                    else:
                        self._new_goal(a, changed=True)
                elif a.blocked > 2.5 and a.phase == "approach":
                    a.phase = "return"
                return
            a.velocity[:] = (candidate - a.xy) / TICK
            a.xy = candidate
            a.blocked = 0.
            if distance > speed * TICK + 1e-8:
                return

        if a.phase == "approach":
            a.phase = "inspect" if worker else "raise_forks"
            a.wait = float(self.rng.uniform(1., 3.)) if worker else 0.
        elif a.phase == "return":
            self._new_goal(a)
        else:
            a.node = a.path.popleft()
            if worker and a.path and self.rng.random() < 0.15:
                self._new_goal(a, changed=True)
            elif a.path and self.rng.random() < 0.12:
                a.wait = float(self.rng.uniform(0.3, 1.7))

    def advance(self, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        # Compensated summation keeps 2 ms and 100 ms callers on the same tick.
        increment = dt - self._clock_error
        updated = self.time + increment
        self._clock_error = (updated - self.time) - increment
        self.time = updated
        target = math.floor(self.time / TICK + 1e-7)
        while self.ticks < target:
            for a in self.actors:
                self._tick(a)
            self.ticks += 1

    def observe(self):
        """Observable state only. Positions and dimensions in metres, angles in radians."""
        return {"time_s": round(self.time, 9), "observation_source": "simulator",
                "agents": [{"id": a.meta["id"], "kind": a.meta["kind"],
                            "position_xy_m": a.xy.tolist(), "velocity_xy_mps": a.velocity.tolist(),
                            "yaw_rad": a.yaw, "sin_yaw": math.sin(a.yaw), "cos_yaw": math.cos(a.yaw),
                            "angular_velocity_radps": a.omega, "dimensions_m": list(a.meta["dimensions_m"]),
                            "lift_height_m": a.lift, "lift_velocity_mps": a.lift_rate,
                            "lift_mask": a.meta["kind"] == "forklift"} for a in self.actors]}

    def privileged_state(self):
        """Only for training targets or evaluation."""
        return {"time_s": round(self.time, 9),
                "agents": [{"id": a.meta["id"], "goal": a.goal, "route": list(a.path),
                            "intention": a.intent} for a in self.actors]}
