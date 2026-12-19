"""Kinematic traffic assets for the dynamic warehouse profile.

Actors use top-level mocap bodies, so their collision geoms interact with the
physical drone while a deterministic external policy controls their poses. The
worker and forklift are simplified geometric models, not articulated mechanisms.
"""
from __future__ import annotations

import mujoco
import numpy as np


from envgen.spawn import spawn
from envgen.crew import worker, part


def _box(body, name, pos, size, rgba, physical=True):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba)
    if not physical:
        g.contype = g.conaffinity = 0
    return g


def _capsule(body, name, pos, size, rgba):
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=pos, size=size, rgba=rgba)


def _worker(body, name):
    skin, jacket, trousers, boots = [0.76, 0.56, 0.40, 1], [0.98, 0.62, 0.08, 1], [0.15, 0.23, 0.31, 1], [0.10, 0.12, 0.13, 1]
    for side, y in (("l", 0.105), ("r", -0.105)):
        _capsule(body, f"{name}_{side}_leg", [0, y, 0.43], [0.075, 0.28], trousers)
        _box(body, f"{name}_{side}_boot", [0.04, y, 0.075], [0.125, 0.077, 0.075], boots)
        _capsule(body, f"{name}_{side}_arm", [0, y * 1.97, 1.08], [0.055, 0.22], jacket)
    _capsule(body, f"{name}_torso", [0, 0, 1.12], [0.18, 0.22], jacket)
    _box(body, f"{name}_vest_band", [0, 0, 1.04], [0.182, 0.183, 0.038], [0.92, 0.94, 0.86, 1], False)
    body.add_geom(name=f"{name}_head", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  pos=[0, 0, 1.58], size=[0.115], rgba=skin)
    body.add_geom(name=f"{name}_hardhat", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                  pos=[0, 0, 1.68], size=[0.145, 0.133, 0.085], rgba=[0.98, 0.78, 0.10, 1])


def _forklift(body, name, forks):
    yellow, dark, rubber = [0.93, 0.66, 0.12, 1], [0.18, 0.21, 0.25, 1], [0.08, 0.08, 0.09, 1]
    # Compact electric warehouse forklift. x is forward, including forks.
    _box(body, f"{name}_chassis", [-0.12, 0, 0.22], [0.46, 0.32, 0.16], yellow)
    _box(body, f"{name}_counterweight", [-0.38, 0, 0.50], [0.19, 0.32, 0.16], yellow)
    _box(body, f"{name}_seat", [-0.12, 0, 0.50], [0.14, 0.14, 0.07], dark)
    for side, y in (("l", 0.32), ("r", -0.32)):
        for front, x in (("front", 0.22), ("rear", -0.39)):
            body.add_geom(name=f"{name}_{side}_{front}_wheel", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          pos=[x, y, 0.14], size=[0.14, 0.055], quat=[0.70710678, 0.70710678, 0, 0], rgba=rubber)
        for suffix, x in (("f", 0.17), ("b", -0.36)):
            _box(body, f"{name}_guard_{side}_{suffix}", [x, y * 0.82, 0.91], [0.035, 0.035, 0.52], dark)
        _box(body, f"{name}_mast_{side}", [0.37, y * 0.66, 0.67], [0.045, 0.05, 0.61], dark)
        _box(forks, f"{name}_fork_{side}", [0.55, y * 0.56, 0.0], [0.21, 0.043, 0.033], dark)
    _box(body, f"{name}_guard_roof", [-0.10, 0, 1.43], [0.32, 0.31, 0.035], dark)



def add_traffic(spec, cfg, navigation, start, seed):
    traffic = spawn(cfg, navigation, start, seed)
    nodes = {p["id"]: p["position"][:2] for p in navigation["landmarks"]}
    for agent in traffic["agents"]:
        name, yaw = agent["id"], agent["initial_yaw"]
        xy = nodes[agent["spawn"]]
        quat = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        body = spec.worldbody.add_body(name=name, pos=[*xy, 0], mocap=True, quat=quat)
        if agent["kind"] == "worker":
            if cfg.showcase:
                worker(spec.worldbody, body, agent, xy)
            else:
                _worker(body, name)
        else:
            forks = spec.worldbody.add_body(name=name + "_forks", pos=[*xy, 0.12],
                                            mocap=True, quat=quat)
            _forklift(body, name, forks)
            if cfg.showcase:
                _equipment(body, forks)
    return traffic


def _equipment(body, forks):
    """Hydraulic carriage, safety cage, hubs, wheel column and work lamps."""
    box = mujoco.mjtGeom.mjGEOM_BOX
    steel, rubber, chrome = (.19,.23,.26), (.065,.076,.085), (.63,.68,.69)
    for s in (-1,1):
        for x in (-.39,.22):
            part(body,f"hub_{s}_{x}",mujoco.mjtGeom.mjGEOM_CYLINDER,
                 (x,s*.371,.14),(.084,.005),steel,quat=(.707107,.707107,0,0))
            part(body,f"axle_{s}_{x}",mujoco.mjtGeom.mjGEOM_CYLINDER,
                 (x,s*.376,.14),(.035,.005),chrome,quat=(.707107,.707107,0,0))
        part(body,f"rail_{s}",box,(.418,s*.212,.67),(.012,.024,.597),chrome)
        part(body,f"lamp_{s}",box,(.226,s*.22,1.412),(.022,.056,.03),(1.,.96,.79))
        part(body,f"brake_{s}",box,(-.575,s*.225,.535),(.012,.064,.034),(.98,.095,.025))
        part(forks,f"heel_{s}",box,(.451,s*.18,.122),(.018,.04,.135),steel,True)
    part(forks,"carriage",box,(.443,0,.152),(.025,.275,.059),rubber,True)
    part(body,"seatback",box,(-.288,0,.69),(.036,.16,.18),rubber,True)
    part(body,"column",box,(.126,0,.558),(.032,.032,.17),steel)
    part(body,"steering",mujoco.mjtGeom.mjGEOM_CYLINDER,(.126,0,.74),(.114,.018),rubber)
    part(body,"hydraulics",box,(.39,0,.627),(.032,.028,.56),steel)
    part(body,"safety_beacon",mujoco.mjtGeom.mjGEOM_CYLINDER,(-.32,0,1.389),(.046,.026),(1.,.44,.015))
    for k in range(5):
        part(body,f"vent_{k}",box,(-.574,0,.42+.043*k),(.006,.135,.009),rubber)
