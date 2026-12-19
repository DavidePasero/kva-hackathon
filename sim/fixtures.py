"""Scene fixtures for tests and demos: obstacles added to a spec with MjSpec (vendored files untouched)."""
import mujoco


def add_static_box(spec: mujoco.MjSpec, name: str, center, size) -> None:
    """A static box obstacle of full size `size` (x, y, z metres) centred at `center`."""
    spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in size],
                            pos=list(center), rgba=[0.9, 0.3, 0.2, 1.0])
