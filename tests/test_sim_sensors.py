"""Simulated sensors (IMU, noisy position fix, lidar rangefinders) and the FlightSim loop (headless)."""
import mujoco
import numpy as np

from sim.crazyflie import load_spec
from sim.flight import FlightSim
from sim.sensors import add_lidar, position_fix, read_lidar


def test_imu_at_rest_reads_gravity_reaction():
    sim = FlightSim(load_spec(), seed=0)
    imu, _, _ = sim.sense()
    assert np.allclose(imu.accel, [0, 0, 9.81], atol=0.05)
    assert np.allclose(imu.quat, [1, 0, 0, 0], atol=1e-6)


def test_position_fix_noise_and_determinism():
    a, b = FlightSim(load_spec(), seed=3), FlightSim(load_spec(), seed=3)
    fa = np.array([position_fix(a.data, a.rng, 0.05) for _ in range(4000)])
    fb = np.array([position_fix(b.data, b.rng, 0.05) for _ in range(4000)])
    assert np.array_equal(fa, fb)
    assert abs(fa[:, 0].std() - 0.05) < 0.005


def test_lidar_sees_a_wall_and_not_itself():
    spec = load_spec()
    names = add_lidar(spec)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 2, 2], pos=[1.0, 0, 1])
    sim = FlightSim(spec, seed=0, start_pos=[0, 0, 1.0])
    scan = read_lidar(sim.model, sim.data)
    assert len(names) == 74 == len(scan.ranges)
    fwd = np.argmax(scan.directions_body @ [1, 0, 0])
    assert abs(scan.ranges[fwd] - 0.95) < 0.03          # wall face at x = 0.95
    back = np.argmax(scan.directions_body @ [-1, 0, 0])
    assert scan.ranges[back] == -1.0                     # nothing behind, and no self-hit


def test_contacts_detected():
    spec = load_spec()
    spec.worldbody.add_geom(name="block", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.2], pos=[0, 0, 0.2])
    sim = FlightSim(spec, seed=0, start_pos=[0, 0, 0.45])
    for _ in range(300):
        sim.step(np.zeros(4))                            # falls onto the block
    assert "block" in sim.drone_contacts()
