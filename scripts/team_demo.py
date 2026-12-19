"""Headless interface smoke test. No network, trained weights or graphics required."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.session import WarehouseSession


def main():
    sim = WarehouseSession(seed=0, episode_seed=0)
    print(sim.description)
    state = sim.observe()
    while sim.model_input() is None:
        state = sim.step(sim.hover_control)
        if state["collision"]:
            raise RuntimeError("contact during warm-up")
    batch = sim.model_input()
    print("Time in seconds:", round(state["time_s"], 2))
    print("NPC order:", batch["ids"])
    print("History shape:", batch["history"].shape)
    print("Lift mask:", batch["lift_mask"])
    print("Ready for predictor input")


if __name__ == "__main__":
    main()
