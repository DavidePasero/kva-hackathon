"""Interactive physics demo using the existing viewer and NPC runtime."""
import math
from queue import Empty, SimpleQueue
import time

import mujoco

from sim.crazyflie import HOVER_KEY, check_render_budget
from sim.demo_flight import DemoFlight
from sim.viewer import launch_passive


def run_steps(model, data, traffic, flight, count):
    """Advance the actual physics using the demo controller; detect drone contacts."""
    collision = False
    drone = model.body("cf2").id
    for _ in range(count):
        data.ctrl[:] = flight.control(data)
        traffic.step()
        if data.ncon:
            collision |= any(drone in model.geom_bodyid[c.geom] for c in data.contact)
    return collision


ROOF_GROUP = 5


def configure_camera(viewer, model, camera):
    """Select a mouse-controlled overview or a fixed inspection camera."""
    with viewer.lock():
        if camera == "free":
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.fixedcamid = -1
            viewer.cam.trackbodyid = -1
            viewer.cam.lookat[:] = model.stat.center
            viewer.cam.distance = model.stat.extent * 1.1
            viewer.cam.elevation, viewer.cam.azimuth = -60, 65
            viewer.opt.geomgroup[ROOF_GROUP] = 0
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera(camera).id
            viewer.opt.geomgroup[ROOF_GROUP] = 1


def run_live(model, data, traffic, layout, episode_seed, *, seconds=None):
    """Open a live simulation, viewed from the aisle or the drone."""
    check_render_budget(model)
    dt = float(model.opt.timestep)
    flight = DemoFlight(model, layout)
    commands = SimpleQueue()
    paused = False
    warned = False
    frame = 0

    def reset():
        mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
        traffic.reset(episode_seed)

    # Put only the decorative ceiling in its own viewer visibility group.
    # This leaves walls, shelves, workers and physical collision geometry intact.
    roof_ids = [i for i in range(model.ngeom)
                if model.geom(i).name == "ceiling" or model.geom(i).name.startswith("roof_rib_")]
    model.geom_group[roof_ids] = ROOF_GROUP

    reset()
    print("LIVE MuJoCo | scripted flight demo (not MPC)", flush=True)
    print("Keys: 1 free orbit | 2 aisle | 3 chase | 4 onboard | P pause | R reset", flush=True)
    with launch_passive(model, data, key_callback=commands.put) as viewer:
        configure_camera(viewer, model, "free")
        print("Free orbit: drag to rotate, scroll to zoom, right-drag to pan.", flush=True)
        while viewer.is_running() and (seconds is None or data.time < seconds):
            start = time.perf_counter()
            while True:
                try:
                    key = commands.get_nowait()
                except Empty:
                    break
                if key == ord("P"):
                    paused = not paused
                elif key == ord("R"):
                    with viewer.lock():
                        reset()
                    frame = 0
                    warned = False
                    paused = False
                elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    configure_camera(viewer, model, ("free", "aisle", "track", "cf2_rgb")[key-ord("1")])
            if not paused:
                # The fractional timestep remainder is carried between viewer frames.
                count = math.floor((frame+1)/(30*dt)) - math.floor(frame/(30*dt))
                if seconds is not None:
                    count = min(count, max(0, math.ceil((seconds-data.time)/dt)))
                with viewer.lock():
                    collision = run_steps(model, data, traffic, flight, count)
                frame += 1
                if collision and not warned:
                    print(f"Drone contact at t={data.time:.2f} s", flush=True)
                    warned = True
            viewer.sync()
            time.sleep(max(0., 1/30 - (time.perf_counter()-start)))
