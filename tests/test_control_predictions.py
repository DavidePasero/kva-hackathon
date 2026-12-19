"""NN prediction layer: mode selection, worst-case zones, staleness, adapter; criterion 4 with a crossing NPC."""
from dataclasses import replace

import numpy as np

from control.config import ControllerConfig
from control.controller import FlightController
from control.predictions import PredictionLayer, select_modes
from control.types import NpcPrediction, Status, predictions_from_world_model
from envgen.warehouse import generate, public_layout
from sim.fixtures import ScriptedNpc, add_npc, synthetic_prediction, update_npcs
from sim.flight import FlightSim, run, until_arrived

CFG = ControllerConfig()
R_INS = 0.1
HUMAN = np.array([0.5, 0.5, 1.8])
V_HUMAN = dict(CFG.v_max_npc)["human"]


def walking_pred(stamp, probs=(0.7, 0.3), speed=1.0):
    """Human at the origin; mode 0 walks +x at `speed`, mode 1 stands still."""
    t = 0.1 * np.arange(1, 51)
    traj = np.zeros((2, 50, 6))
    traj[0, :, 0], traj[0, :, 2] = speed * t, speed
    return NpcPrediction("h1", "human", stamp, np.zeros(3), HUMAN, traj, np.array(probs))


def test_select_modes():
    assert select_modes(np.array([0.65, 0.32, 0.03]), 0.05) == ([0, 1], [2])
    assert select_modes(np.array([0.6, 0.3, 0.1]), 0.05) == ([0, 1, 2], [])


def test_bad_probabilities_are_cleaned():                 # Review Focus 3
    assert select_modes(np.array([np.nan, 2.0, 2.0]), 0.05) == ([1, 2], [])


def test_stale_prediction_becomes_worst_case():            # Review Focus 3: never dropped
    layer, t_now = PredictionLayer(replace(CFG, eps=0.05)), 10.0    # eps 0.05: both modes (0.7, 0.3) are hard
    times = t_now + np.array([0.1, 1.0])
    layer.update([walking_pred(stamp=t_now - 0.05)])
    fresh = layer.hard_boxes(times, t_now, R_INS)
    layer.update([walking_pred(stamp=t_now - 1.5)])
    stale = layer.hard_boxes(times, t_now, R_INS)
    assert len(fresh[1]) == 2                              # beyond 0.5 s: the two hard modes, no worst-case zone
    assert len(stale[0]) == len(stale[1]) == 1             # stale: worst-case zone only, over the whole horizon
    assert stale[1][0].hi[0] - stale[1][0].lo[0] > 4.0     # grown at the worst-case speed for 2.5 s since the observation


def test_future_stamp_treated_as_now():                    # Review Focus 3
    layer, t_now, times = PredictionLayer(CFG), 10.0, 10.0 + np.array([0.1, 0.3, 1.0])
    layer.update([walking_pred(stamp=t_now)])
    a = layer.hard_boxes(times, t_now, R_INS)
    layer.update([walking_pred(stamp=t_now + 0.3)])
    b = layer.hard_boxes(times, t_now, R_INS)
    assert all(np.allclose(x.lo, y.lo) and np.allclose(x.hi, y.hi) for sa, sb in zip(a, b) for x, y in zip(sa, sb))


def test_worst_case_zone_grows_at_npc_speed():
    layer, t_now = PredictionLayer(CFG), 10.0
    layer.update([walking_pred(stamp=t_now)])
    wc = layer.hard_boxes(np.array([t_now + 0.5]), t_now, R_INS)[0][0]   # worst-case zone listed first
    assert abs((wc.hi[0] - wc.lo[0]) / 2 - (0.25 + R_INS + V_HUMAN * 0.5)) < 1e-6


def test_soft_mode_costs_but_never_rejects():
    layer, t_now = PredictionLayer(CFG), 10.0
    layer.update([walking_pred(stamp=t_now, probs=(0.97, 0.03), speed=-1.0)])   # mode 1 (3%) stands at origin
    pts = np.array([[[0.0, 0.0, 1.0]] * 2, [[0.0, 3.0, 1.0]] * 2])            # sample 0 sits where mode 1 stands
    cost, rejected = layer.evaluate(pts, t_now + np.array([1.0, 1.5]), t_now, R_INS)
    assert cost[0] > cost[1] and not rejected.any()


def test_adapter_from_world_model_tensors():
    rng = np.random.default_rng(0)
    probs = rng.random((1, 2, 5)); probs /= probs.sum(-1, keepdims=True)
    preds = predictions_from_world_model(rng.random((1, 2, 5, 50, 6)), probs, ["a", "b"], ["human", "forklift"],
                                         np.zeros((2, 3)), np.array([HUMAN, [2.0, 1.0, 2.2]]), stamp=3.0)
    assert len(preds) == 2 and preds[1].trajectories.shape == (5, 50, 6) and preds[1].npc_type == "forklift"


def test_criterion_4_crossing_npc():
    wh = generate(0)
    layout = public_layout(wh.semantic_map)
    npc = ScriptedNpc("worker", "human", (0.5, 0.5, 1.8), np.array([[-1.5, -0.5], [-1.5, 4.5]]), speed=1.2, t0=0.5)
    add_npc(wh.spec, npc)
    sim = FlightSim(wh.spec, seed=0, noise_sigma=0.05)
    ctl = FlightController(layout, CFG, seed=0)
    ctl.go_to_aisle(1, "far")

    def on_step(s):
        update_npcs(s.model, s.data, [npc], s.t)
        if round(s.t / 0.002) % 50 == 0:                   # predictions at 10 Hz
            ctl.update_predictions([synthetic_prediction(npc, s.t, probs=(0.65, 0.32, 0.03))])

    log = run(sim, ctl, 60.0, on_step=on_step, until=until_arrived(0.5))
    assert not log.contacts and log.status[-1] == Status.ARRIVED
