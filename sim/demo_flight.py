"""Small physics-driven flight demonstration, separate from the team's controller.

The route is predefined for exhibiting the environment. It uses no learned
predictions, private NPC state or camera ground truth.
"""
import numpy as np


def _segment(a, b, t, duration):
    """Quintic position interpolation plus analytic velocity and acceleration."""
    u = np.clip(t / duration, 0., 1.)
    s = u**3 * (10. - 15.*u + 6.*u*u)
    ds = 30.*u*u*(1.-u)**2 / duration
    dds = 60.*u*(1.-u)*(1.-2.*u) / duration**2
    delta = b-a
    return a + s*delta, ds*delta, dds*delta


class DemoFlight:
    """Track a scripted aisle out-and-back using the four Crazyflie actuators."""

    def __init__(self, model, layout, cycle=True):
        self.mass = float(model.body("cf2").mass[0])
        self.g = abs(float(model.opt.gravity[2]))
        # Read signed moment gears instead of assuming the vendored torque scale.
        self.moment_gear = np.diag(model.actuator_gear[1:4, 3:6]).copy()
        self.home = np.asarray(layout["drone_start"]["pos"], dtype=float)
        self.high = self.home.copy()
        self.high[2] = 2.1
        self.end = self.high.copy()
        self.end[0] = layout["racks"][0]["x_range"][1] - .5
        self.travel = max(10., 2.0*np.linalg.norm(self.end-self.high))
        self.cycle = cycle
        self.duration = 4. + self.travel*2.

    def target(self, t):
        if t < 4.:
            return _segment(self.home, self.high, t, 4.)
        t -= 4.
        if self.cycle:
            t %= 2*self.travel
        if t < self.travel:
            return _segment(self.high, self.end, t, self.travel)
        return _segment(self.end, self.high, t-self.travel, self.travel)

    def control(self, data, target=None):
        """Position/attitude PD control. Never directly modifies the drone pose."""
        position, velocity, acceleration = self.target(data.time) if target is None else target
        error = position - data.qpos[:3]
        dv = velocity - data.qvel[:3]
        correction = acceleration + np.array([1.25,1.25,2.4])*error + np.array([1.85,1.85,2.5])*dv
        correction[:2] = np.clip(correction[:2], -.65, .65)
        correction[2] = np.clip(correction[2], -1.6, 1.6)
        force = self.mass*(correction + [0.,0.,self.g])

        # Desired body z aligns with thrust. Desired heading points along +x.
        z = force / np.linalg.norm(force)
        y = np.cross(z, [1.,0.,0.])
        y /= np.linalg.norm(y)
        desired = np.column_stack((np.cross(y,z), y, z))
        # MuJoCo stores quaternions w,x,y,z and angular velocities in the body frame.
        w,x,y,z = data.qpos[3:7]
        orientation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        err = .5*(desired.T @ orientation - orientation.T @ desired)
        rot_error = np.array([err[2,1],err[0,2],err[1,0]])
        # Convert the desired body torque to normalized actuator commands.
        # This preserves the demo gains if the control team changes torque authority.
        moment = -(.00021*rot_error + .00010*data.qvel[3:6])
        ctrl_moments = np.clip(moment / self.moment_gear, -1., 1.)
        thrust = np.clip(force @ orientation[:,2], 0., .35)
        return np.r_[thrust, ctrl_moments]
