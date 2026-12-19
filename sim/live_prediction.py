"""Live NPC traffic inside a FlightSim, with world-model predictions fed to the flight controller.

    traffic = LiveTraffic(sim, wh.semantic_map, layout, controller=ctl)   # 2 s warm-up: predictions from t=0
    run(sim, ctl, 30.0, on_step=traffic)

Only public observations (`TrafficPolicy.observe()`: pose, velocity, size, lift) reach the world model;
goals, routes and intentions (`privileged_state`) never do. Predictions are stamped with sim time.
"""
from collections import deque

import mujoco
import numpy as np

from control.types import NpcPrediction
from sim.prediction_bridge import controller_predictions
from sim.traffic import TrafficRuntime
from sim.world_data import HISTORY, HZ, live_history


class LivePredictor:
    """10 Hz observations -> world model -> controller NpcPredictions (empty until 2 s of history)."""

    def __init__(self, layout: dict, model=None):
        if model is None:
            from worldmodel import WorldModel          # torch import only when the model is actually used
            model = WorldModel.load()
        self.model, self.layout = model, layout
        self.frames = deque(maxlen=HISTORY)
        self.last = None                                # last raw world-model output (for visualisation)

    def observe(self, observation: dict, t_sim: float) -> list[NpcPrediction]:
        if self.frames and {a["id"] for a in observation["agents"]} != {a["id"] for a in self.frames[-1]["agents"]}:
            self.frames.clear()                         # actor set changed: restart the history window
        self.frames.append(observation)
        if len(self.frames) < HISTORY or not observation["agents"]:
            return []
        batch = live_history(self.frames, self.layout)
        batch["stamp"] = float(t_sim)                   # controller clock, not the traffic clock
        out = self.model.predict_batch(batch)
        self.last = out
        msgs = controller_predictions(batch, out["trajectories"], out["probabilities"], out["intentions"])
        return [NpcPrediction(m["npc_id"], m["npc_type"], m["stamp"], np.asarray(m["last_obs"], float),
                              np.asarray(m["dims"], float), m["trajectories"], m["probs"], m["dt"])
                for m in msgs]


class LiveTraffic:
    """`on_step` hook for `sim.flight.run`: moves the NPC mocap bodies every physics step and, every
    0.1 s, sends world-model predictions to `controller.update_predictions` (if a controller is given)."""

    def __init__(self, sim, semantic_map: dict, layout: dict, controller=None, episode_seed: int = 0,
                 predictor: LivePredictor | None = None, warmup_s: float = HISTORY / HZ, setup=None):
        self.sim, self.controller = sim, controller
        self.dt = float(sim.model.opt.timestep)
        self.every = round(1.0 / (HZ * self.dt))
        if not np.isclose(self.every * self.dt, 1.0 / HZ):
            raise ValueError("physics timestep must divide a 10 Hz interval")
        self.runtime = TrafficRuntime(sim.model, sim.data, semantic_map, episode_seed)
        self.runtime.reset(episode_seed)
        if setup is not None:
            setup(self.runtime)                         # demo scripting: place NPCs / assign jobs before warm-up
            self.runtime._sync()
        self.predictor = predictor if predictor is not None else (LivePredictor(layout) if controller else None)
        self.predictions: list[NpcPrediction] = []
        self.n_updates = 0
        self._n = 0
        # Warm-up: traffic runs for `warmup_s` before the drone starts, so the history window is full at t=0.
        for i in range(int(round(warmup_s / self.dt))):
            self.runtime.advance(self.dt)
            if (i + 1) % self.every == 0 and i + 1 < round(warmup_s / self.dt):
                self._observe(t_sim=sim.t - warmup_s + (i + 1) * self.dt)
        mujoco.mj_forward(sim.model, sim.data)
        self._observe(sim.t)

    def _observe(self, t_sim: float) -> None:
        if self.predictor is None:
            return
        preds = self.predictor.observe(self.runtime.observe(), t_sim)
        if preds:
            self.predictions = preds
            self.n_updates += 1
            if self.controller is not None:
                self.controller.update_predictions(preds)

    def __call__(self, sim) -> None:
        self.runtime.advance(self.dt)
        self._n += 1
        if self._n % self.every == 0:
            self._observe(sim.t)

    def npc_positions(self) -> dict[str, np.ndarray]:
        """True NPC xy (for evaluation / metrics only)."""
        return {a["id"]: np.asarray(a["position_xy_m"]) for a in self.runtime.observe()["agents"]}
