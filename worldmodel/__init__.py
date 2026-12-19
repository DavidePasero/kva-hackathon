"""NPC world model: probabilistic multimodal trajectory + intention prediction (PyTorch).

No MuJoCo, no ground truth at inference: inputs are observable NPC histories built by
sim.world_data (positions, velocities, headings, sizes, fork height, public layout context).
"""
from worldmodel.predictor import WorldModel
from worldmodel.risk import DANGER, LOW_RISK, occupancy_probability, risk_boxes, risk_level

__all__ = ["WorldModel", "risk_boxes", "occupancy_probability", "risk_level", "DANGER", "LOW_RISK"]
