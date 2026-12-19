"""World-model predictions from live NPC traffic, fed to the MPPI flight controller."""
import numpy as np
import pytest

from control.config import ControllerConfig
from control.controller import FlightController
from control.types import NpcPrediction, Status
from envgen.warehouse import WarehouseConfig, generate, public_layout
from sim.flight import FlightSim, run, until_arrived
from sim.live_prediction import LiveTraffic
from sim.sensors import add_lidar
from sim.traffic import TrafficRuntime

SCENE = WarehouseConfig(realistic=True, dynamic=True, showcase=True, n_levels=6, aisle_width=2.8, end_clearance=3.0)


class Recorder:
    def __init__(self):
        self.calls = []

    def update_predictions(self, preds):
        self.calls.append(preds)


def test_live_predictions_reach_the_controller_without_privileged_state(monkeypatch):
    def forbidden(self):
        raise AssertionError("privileged NPC state must not reach the predictor")
    monkeypatch.setattr(TrafficRuntime, "privileged_state", forbidden)
    wh = generate(0, SCENE)
    layout = public_layout(wh.semantic_map)
    sim = FlightSim(wh.spec, seed=0)
    rec = Recorder()
    traffic = LiveTraffic(sim, wh.semantic_map, layout, controller=rec, episode_seed=0)
    assert len(rec.calls) == 1                                # 2 s warm-up: predictions from t = 0
    hover = sim.model.key_ctrl[sim.model.key("hover").id]
    for _ in range(round(0.5 / sim.model.opt.timestep)):
        sim.step(hover)
        traffic(sim)
    assert len(rec.calls) == 6                                # then one update every 0.1 s
    preds = rec.calls[-1]
    agents = traffic.runtime.observe()["agents"]
    assert sorted(p.npc_id for p in preds) == sorted(a["id"] for a in agents)
    for p in preds:
        assert isinstance(p, NpcPrediction) and p.npc_type in ("human", "forklift")
        assert p.stamp == pytest.approx(sim.t) and p.dt == pytest.approx(0.1)
        assert p.trajectories.shape == (5, 50, 6) and np.isfinite(p.trajectories).all()
        assert p.probs.sum() == pytest.approx(1.0) and (p.dims > 0).all()
        a = next(a for a in agents if a["id"] == p.npc_id)
        assert np.allclose(p.last_obs[:2], a["position_xy_m"], atol=0.05)   # sampled at the last 10 Hz tick


def test_flight_among_live_traffic_with_world_model_predictions():
    """Seed 0, traffic episode 0: workers and forklifts cross the drone's route to the far end of aisle 1.
    The controller flies over them (reference raised above their predicted boxes) and comes back down."""
    wh = generate(0, SCENE)
    layout = public_layout(wh.semantic_map)
    add_lidar(wh.spec)
    sim = FlightSim(wh.spec, seed=0, noise_sigma=0.05)
    ctl = FlightController(layout, ControllerConfig(), seed=0)
    traffic = LiveTraffic(sim, wh.semantic_map, layout, controller=ctl, episode_seed=0)
    ctl.go_to_aisle(1, "far")
    gaps, over_heads = [], []
    agents = {a["id"]: a for a in traffic.runtime.observe()["agents"]}

    def on_step(s):
        traffic(s)
        if traffic._n % 25 == 0:
            p = s.true_pos()
            for name, q in traffic.npc_positions().items():
                d = np.linalg.norm(p[:2] - q)
                gaps.append(d)
                if d < 0.6:                                  # roughly above the NPC: record vertical clearance
                    over_heads.append(p[2] - agents[name]["dimensions_m"][2])

    log = run(sim, ctl, 40.0, on_step=on_step, until=until_arrived(0.5))
    assert traffic.n_updates >= 10 * log.t[-1]               # predictions kept flowing at 10 Hz
    assert not log.contacts
    assert log.status[-1] == Status.ARRIVED
    assert Status.ESCAPING not in log.status                 # flew over instead of backing out
    assert over_heads and min(over_heads) >= 0.25            # passed over an NPC, well above its head
    assert log.pos[-1, 2] < 1.2                              # back down at the target altitude
