"""Kinematic worker rig, in metres in the worker's forward/left/up frame."""
import math



def worker_pose(distance, walking, inspecting):
    """Foot stance tracks distance travelled. Each leg has two equal length links."""
    poses = {}
    for side, sign in (("l", 1), ("r", -1)):
        phase = (distance / 0.68 + (0.5 if sign < 0 else 0)) % 1
        # A planted foot travels backwards in the body frame. Lift for recovery.
        stride = 0.17 - 0.68 * phase if phase < 0.5 else -0.17 * math.cos(2 * math.pi * (phase - .5))
        x = walking * stride
        lift = .085 * walking * max(0., -math.sin(2 * math.pi * phase)) ** 2
        y = sign * .091
        dz = .80 - lift
        half = math.acos(min(1., math.hypot(x, dz) / .82))
        thigh = math.atan2(x, dz) + half
        shin = thigh - 2*half
        poses[side+"_thigh"] = (0., y, .89, thigh)
        poses[side+"_shin"] = (.41*math.sin(thigh), y, .89-.41*math.cos(thigh), shin)
        poses[side+"_boot"] = (x, y, .09+lift, 0.)
        # Opposite arm swing and a right-handed reach during a shelf check.
        reach = inspecting if sign < 0 else 0.
        angle = -.10 - 1.15*x + .26*reach
        poses[side+"_sleeve"] = (0., sign*.197, 1.38, angle)
        poses[side+"_forearm"] = (.295*math.sin(angle), sign*.197,
                                   1.38-.295*math.cos(angle), angle+.27+.54*reach)
    return poses


def world_pose(xy, yaw, pose):
    x, y, z, angle = pose
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(yaw/2), math.sin(yaw/2)
    u, v = math.cos(angle/2), math.sin(angle/2)
    return ([xy[0]+c*x-s*y, xy[1]+s*x+c*y, z], [a*u, b*v, -a*v, b*u])
