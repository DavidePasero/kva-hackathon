"""Public integration boundary for language, prediction, control and camera clients."""
from collections import deque
from copy import deepcopy

import mujoco
import numpy as np

from envgen.description import describe_csv, describe_layout, describe_markdown
from envgen.warehouse import WarehouseConfig, generate, public_layout
from sim.crazyflie import CAMERA, DRONE_BODY, HOVER_KEY, render_rgb
from sim.prediction_bridge import planner_predictions  # backwards-compatible re-export
from sim.traffic import TrafficRuntime
from sim.world_data import HISTORY, HZ, live_history


class WarehouseSession:
    """One seeded dynamic scene. step() advances one 10 Hz observation interval."""

    def __init__(self, seed=0, episode_seed=None, *, cfg=None):
        cfg = cfg or WarehouseConfig(realistic=True, dynamic=True, showcase=True,
                                     n_levels=6, aisle_width=2.8, end_clearance=3.)
        if not cfg.dynamic:
            raise ValueError("WarehouseSession requires a dynamic configuration")
        wh = generate(seed, cfg)
        self._layout = public_layout(wh.semantic_map)
        self.description = describe_layout(self._layout)
        self.markdown = describe_markdown(self._layout)
        self.blocks_csv = describe_csv(self._layout)
        self._model = wh.spec.compile()
        self._data = mujoco.MjData(self._model)
        self._key = self._model.key(HOVER_KEY).id
        self._drone = self._model.body(DRONE_BODY).id
        self._frames = deque(maxlen=HISTORY)
        self.dt = float(self._model.opt.timestep)
        self._steps = round(1 / (HZ * self.dt))
        if not np.isclose(self._steps*self.dt, 1/HZ):
            raise ValueError("physics timestep must divide a 10 Hz interval")
        self._traffic = TrafficRuntime(self._model, self._data, wh.semantic_map, episode_seed)
        self.reset(seed if episode_seed is None else episode_seed)

    @property
    def layout(self):
        return deepcopy(self._layout)

    @property
    def hover_control(self):
        return self._model.key_ctrl[self._key].copy()

    def reset(self, episode_seed=None):
        """Restart with the current episode seed unless another is supplied."""
        if episode_seed is not None:
            self._seed = episode_seed
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._key)
        self._traffic.reset(self._seed)
        self._frames.clear()
        self._frames.append(self._traffic.observe())
        self._collision = False
        return self.observe()

    def _drone_state(self):
        return dict(time_s=float(self._data.time), qpos=self._data.qpos.copy(),
                    qvel=self._data.qvel.copy())

    def observe(self):
        """Return copies of public state and any contact during the last interval."""
        return dict(**self._drone_state(), agents=deepcopy(self._frames[-1]["agents"]),
                    collision=self._collision)

    def model_input(self):
        """Return None during warm-up or with no actors. No synthetic padding in live mode."""
        if len(self._frames) < HISTORY or not self._frames[-1]["agents"]:
            return None
        return live_history(self._frames, self._layout)

    def _control(self, command):
        values = np.asarray(command, dtype=float)
        lo, hi = self._model.actuator_ctrlrange.T
        if values.shape != (4,) or not np.isfinite(values).all() or (values < lo).any() or (values > hi).any():
            raise ValueError("expected thrust in [0,.35] N and three normalized moments in [-1,1]")
        return values

    def _has_contact(self):
        return any(self._drone in self._model.geom_bodyid[c.geom] for c in self._data.contact)

    def step(self, control):
        """Hold one four-vector or call control(drone_state) at each physics tick."""
        feedback = callable(control)
        if not feedback:
            self._data.ctrl[:] = self._control(control)
        self._collision = False
        for _ in range(self._steps):
            if feedback:
                self._data.ctrl[:] = self._control(control(self._drone_state()))
            self._traffic.step()
            if self._data.ncon:
                self._collision |= self._has_contact()
        mujoco.mj_forward(self._model, self._data)
        self._collision |= self._has_contact()
        self._frames.append(self._traffic.observe())
        return self.observe()

    def camera(self, width=1280, height=960):
        """Actual onboard RGB image. Requires a working graphics context."""
        return render_rgb(self._model, self._data, CAMERA, width, height)
