"""Simulated sensors on the Crazyflie: IMU (Menagerie sensors), noisy position fix, lidar (ray casts).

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
    """Add lidar ray sites on the drone body (3 rings + up + down). Returns site names in ray order.

    Rays are cast with one `mj_multiRay` call when the scan is read (`read_lidar`), not as rangefinder
    sensors: MuJoCo computes sensors on every physics step, and 74 rangefinders made each 2 ms step
    ~8x slower although the controller reads the lidar at 50 Hz. Same ray test (all geom groups,
    static geoms included, the drone body excluded)."""
    body = spec.body(DRONE_BODY)
    names = []
    for i, d in enumerate(lidar_directions(n_azimuth, elevations_deg)):
        site = f"{LIDAR_PREFIX}site_{i}"
        body.add_site(name=site, pos=[0, 0, 0], quat=_quat_z_to(d), size=[0.002, 0.002, 0.002])
        names.append(site)
    return names


_SITES: dict[int, np.ndarray] = {}


def _lidar_sites(model: mujoco.MjModel) -> np.ndarray:
    key = id(model)
    if key not in _SITES:
        ids, i = [], 0
        while True:
            try:
                ids.append(model.site(f"{LIDAR_PREFIX}site_{i}").id)
            except KeyError:
                break
            i += 1
        _SITES[key] = np.array(ids, int)
    return _SITES[key]


def has_lidar(model: mujoco.MjModel) -> bool:
    return len(_lidar_sites(model)) > 0


def read_lidar(model: mujoco.MjModel, data: mujoco.MjData, max_range: float = 4.0) -> LidarScan:
    sids = _lidar_sites(model)
    n = len(sids)
    dirs_body = np.array([model.site_quat[s] for s in sids])
    mats = np.zeros((n, 9))
    for k in range(n):
        mujoco.mju_quat2Mat(mats[k], dirs_body[k])
    dirs = mats.reshape(n, 3, 3)[:, :, 2]
    vec = data.site_xmat[sids].reshape(n, 3, 3)[:, :, 2]          # ray directions in the world frame
    pnt = data.site_xpos[sids[0]].copy()                          # all rays start at the body centre
    geomid = np.zeros(n, np.int32)
    dist = np.zeros(n)
    body = int(model.site_bodyid[sids[0]])
    mujoco.mj_multiRay(model, data, pnt, np.ascontiguousarray(vec).ravel(), None, 1, body, geomid, dist, None,
                       n, max_range)
    ranges = np.where((geomid >= 0) & (dist >= 0.0) & (dist <= max_range), dist, -1.0)
    return LidarScan(dirs.reshape(-1, 3), ranges)


def read_imu(model: mujoco.MjModel, data: mujoco.MjData) -> ImuReading:
    return ImuReading(gyro=data.sensor("body_gyro").data.copy(),
                      accel=data.sensor("body_linacc").data.copy(),
                      quat=data.sensor("body_quat").data.copy())


def position_fix(data: mujoco.MjData, rng: np.random.Generator, sigma: float) -> np.ndarray:
    """True drone position plus Gaussian noise (stand-in for UWB beacons)."""
    return data.body(DRONE_BODY).xpos.copy() + rng.normal(0.0, sigma, 3)
