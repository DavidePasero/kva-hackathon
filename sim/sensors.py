"""Simulated sensors on the Crazyflie: IMU (Menagerie sensors), noisy position fix, lidar rangefinders.

The lidar is opt-in (`add_lidar` on a spec before compiling) so scenes that don't need it are unchanged.
"""
import mujoco
import numpy as np

from control.types import ImuReading, LidarScan
from sim.crazyflie import DRONE_BODY

LIDAR_PREFIX = "lidar_"


def _quat_z_to(d: np.ndarray) -> list[float]:
    """Quaternion (wxyz) rotating +z onto unit vector d."""
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, d))
    if c < -1 + 1e-9:
        return [0.0, 1.0, 0.0, 0.0]                      # 180 deg about x
    axis = np.cross(z, d)
    q = np.array([1.0 + c, *axis])
    return list(q / np.linalg.norm(q))


def lidar_directions(n_azimuth: int = 24, elevations_deg=(-30.0, 0.0, 30.0)) -> np.ndarray:
    dirs = []
    for el in np.radians(elevations_deg):
        for az in np.linspace(0, 2 * np.pi, n_azimuth, endpoint=False):
            dirs.append([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    dirs += [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
    return np.array(dirs)


def add_lidar(spec: mujoco.MjSpec, n_azimuth: int = 24, elevations_deg=(-30.0, 0.0, 30.0),
              max_range: float = 4.0) -> list[str]:
    """Add rangefinder rays on the drone body (3 rings + up + down). Returns sensor names in ray order."""
    body = spec.body(DRONE_BODY)
    names = []
    for i, d in enumerate(lidar_directions(n_azimuth, elevations_deg)):
        site = f"{LIDAR_PREFIX}site_{i}"
        body.add_site(name=site, pos=[0, 0, 0], quat=_quat_z_to(d), size=[0.002, 0.002, 0.002])
        name = f"{LIDAR_PREFIX}{i}"
        sensor = spec.add_sensor(name=name, type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
                                 objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site)
        # MjSpec leaves the rangefinder's data spec at 0 (the XML loader defaults it to distance only).
        prm = list(sensor.intprm)
        prm[0] = 1 << int(mujoco.mjtRayDataField.mjRAYDATA_DIST)
        sensor.intprm = prm
        names.append(name)
    return names


def has_lidar(model: mujoco.MjModel) -> bool:
    return any(model.sensor(i).name.startswith(LIDAR_PREFIX) for i in range(model.nsensor))


def read_lidar(model: mujoco.MjModel, data: mujoco.MjData, max_range: float = 4.0) -> LidarScan:
    dirs, ranges = [], []
    i = 0
    while True:
        try:
            sid = model.site(f"{LIDAR_PREFIX}site_{i}").id
        except KeyError:
            break
        q = model.site_quat[sid]
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, q)
        dirs.append(m.reshape(3, 3)[:, 2])
        r = float(data.sensor(f"{LIDAR_PREFIX}{i}").data[0])
        ranges.append(r if 0.0 <= r <= max_range else -1.0)
        i += 1
    return LidarScan(np.array(dirs).reshape(-1, 3), np.array(ranges))


def read_imu(model: mujoco.MjModel, data: mujoco.MjData) -> ImuReading:
    return ImuReading(gyro=data.sensor("body_gyro").data.copy(),
                      accel=data.sensor("body_linacc").data.copy(),
                      quat=data.sensor("body_quat").data.copy())


def position_fix(data: mujoco.MjData, rng: np.random.Generator, sigma: float) -> np.ndarray:
    """True drone position plus Gaussian noise (stand-in for UWB beacons)."""
    return data.body(DRONE_BODY).xpos.copy() + rng.normal(0.0, sigma, 3)
