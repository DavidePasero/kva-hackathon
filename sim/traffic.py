"""MuJoCo adapter and JSONL export for the shared traffic policy."""
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sim.npc import TICK, TrafficPolicy
from sim.gait import worker_pose, world_pose


class TrafficRuntime(TrafficPolicy):
    def __init__(self, model, data, semantic_map, episode_seed=None):
        self.model, self.data = model, data
        self.ids = {}
        self.rigs = {}
        for agent in semantic_map["traffic"]["agents"]:
            name = agent["id"]
            if agent["kind"] == "worker" and semantic_map["config"].get("showcase"):
                self.rigs[name] = {key: int(model.body(name + "_" + key).mocapid[0])
                                   for key in worker_pose(0,0,0)}
            parts = [name, name + "_forks"] if agent["kind"] == "forklift" else [name]
            self.ids[name] = [int(model.body_mocapid[model.body(part).id]) for part in parts]
            if min(self.ids[name]) < 0:
                raise ValueError(f"{name} requires mocap bodies")
        super().__init__(semantic_map, episode_seed)

    def _tick(self, actor):
        super()._tick(actor)
        name = actor.meta["id"]
        if name in self.rigs:
            distance, walk, reach = self.motion[name]
            speed = math.hypot(*actor.velocity)
            walk += .24 * (min(1., speed/.63) - walk)
            reach += .13 * ((actor.intent == "inspect_shelf") - reach)
            self.motion[name] = (distance + speed*TICK, walk, reach)

    def _sync(self):
        for actor in self.actors:
            quat = [math.cos(actor.yaw / 2), 0, 0, math.sin(actor.yaw / 2)]
            for index, mid in enumerate(self.ids[actor.meta["id"]]):
                self.data.mocap_pos[mid] = [*actor.xy, actor.lift if index else 0.]
                self.data.mocap_quat[mid] = quat

            name = actor.meta["id"]
            if name in self.rigs:
                for key, pose in worker_pose(*self.motion[name]).items():
                    mid = self.rigs[name][key]
                    pos, rotation = world_pose(actor.xy, actor.yaw, pose)
                    self.data.mocap_pos[mid] = pos
                    self.data.mocap_quat[mid] = rotation

    def reset(self, episode_seed):
        self.motion = {name: (0.,0.,0.) for name in self.rigs}
        super().reset(episode_seed)
        self._sync()
        mujoco.mj_forward(self.model, self.data)

    def advance(self, dt):
        previous = self.ticks
        super().advance(dt)
        if previous != self.ticks:
            self._sync()

    def step(self, steps=1):
        """Advance traffic and physically step the drone with its existing controls."""
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        for _ in range(steps):
            self.advance(float(self.model.opt.timestep))
            mujoco.mj_step(self.model, self.data)


def record_rollout(runtime: TrafficRuntime, out_dir, episode_seed: int, duration=30.0, sample_dt=0.1):
    """Export time-aligned tracking proxies and clearly separated intention labels.

    This is traffic-only simulated data, with no autonomous drone motion. Future
    position targets can be obtained from later timestamps in the same episode.
    """
    if not np.isfinite(duration) or duration <= 0 or not np.isfinite(sample_dt) or sample_dt <= 0:
        raise ValueError("duration and sample interval must be finite and positive")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    observations = out / "traffic_observations.jsonl"
    intentions = out / "traffic_intentions_privileged.jsonl"
    runtime.reset(episode_seed)
    count = int(math.floor(duration / sample_dt + 1e-9))
    with observations.open("w") as obs, intentions.open("w") as target:
        for i in range(count + 1):
            if i:
                runtime.advance(sample_dt)
            obs.write(json.dumps({"episode_seed": int(episode_seed), **runtime.observe()}) + "\n")
            target.write(json.dumps({"episode_seed": int(episode_seed), **runtime.privileged_state()}) + "\n")
    runtime.reset(episode_seed)
    return observations, intentions, count + 1
