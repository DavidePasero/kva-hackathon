"""Detailed PPE and articulated work clothes for the presentation profile."""
import mujoco

from sim.gait import worker_pose, world_pose

G = mujoco.mjtGeom
NAVY = (.075, .14, .21)
BLACK = (.052, .063, .076)
SILVER = (.84, .89, .85)
GLOVE = (.16, .21, .24)


def part(body, key, kind, pos, size, rgb, physical=False, quat=None):
    g = body.add_geom(name=body.name+"_"+key, type=kind, pos=pos, size=size, rgba=(*rgb, 1.))
    if quat is not None:
        g.quat = quat
    if not physical:
        g.contype = g.conaffinity = 0
        g.group = 2
    return g


def worker(world, body, agent, xy):
    i = int(agent["id"].split("_")[-1])
    skin = ((.59,.34,.21), (.85,.61,.42), (.39,.23,.16))[i%3]
    vest = ((.98,.37,.025), (.76,.86,.075))[i%2]
    helmet = ((1.,.72,.035), (.93,.95,.97))[i%2]
    shirt = ((.12,.24,.34), (.18,.26,.33))[i%2]
    box, oval, tube = G.mjGEOM_BOX, G.mjGEOM_ELLIPSOID, G.mjGEOM_CAPSULE
    part(body,"hips",oval,(0,0,.91),(.116,.17,.134),NAVY,True)
    part(body,"torso",oval,(0,0,1.19),(.117,.18,.278),vest,True)
    part(body,"vest",box,(0,0,1.18),(.114,.151,.216),vest)
    part(body,"belt",box,(0,0,.965),(.113,.149,.025),BLACK)
    part(body,"buckle",box,(.115,0,.965),(.009,.037,.02),SILVER)
    for k,z in enumerate((1.065,1.144)):
        part(body,f"reflector{k}",box,(0,0,z),(.116,.155,.019),SILVER)
        part(body,f"reflector_wrap{k}",oval,(0,0,z),(.118,.185,.021),SILVER)
    for sign in (-1,1):
        for face in (-1,1):
            part(body,f"strip{sign}_{face}",box,(face*.114,sign*.096,1.285),
                 (.003,.018,.116),SILVER)
        part(body,f"ear{sign}",oval,(.005,sign*.084,1.569),(.023,.016,.034),skin)
        part(body,f"strap{sign}",box,(.045,sign*.087,1.594),(.051,.008,.01),BLACK)
    part(body,"zip",box,(.118,0,1.20),(.003,.005,.199),NAVY)
    part(body,"id_card",box,(.118,.056,1.289),(.006,.026,.036),(.94,.94,.9))
    part(body,"id_bar",box,(.125,.056,1.311),(.003,.026,.008),(.09,.26,.44))
    part(body,"utility",box,(0,-.153,.947),(.05,.033,.062),BLACK)
    part(body,"neck",tube,(0,0,1.47),(.064,.046),skin,True)
    part(body,"head",oval,(.012,0,1.58),(.104,.087,.134),skin,True)
    part(body,"jaw",oval,(.042,0,1.52),(.072,.073,.064),skin)
    part(body,"nose",oval,(.113,0,1.562),(.02,.018,.024),skin)
    part(body,"mouth",oval,(.113,0,1.516),(.002,.026,.003),(.28,.136,.10))
    part(body,"hair",oval,(-.043,0,1.609),(.069,.092,.096),(.095,.064,.043))
    part(body,"glasses",oval,(.098,0,1.596),(.031,.094,.028),(.085,.15,.19))
    part(body,"hardhat",oval,(0,0,1.669),(.132,.117,.096),helmet,True)
    part(body,"brim",oval,(.025,0,1.647),(.157,.126,.015),helmet)
    part(body,"crown",oval,(0,0,1.721),(.107,.023,.044),helmet)
    for key, pose in worker_pose(0,0,0).items():
        pos, quat = world_pose(xy, agent["initial_yaw"], pose)
        limb = world.add_body(name=body.name+"_"+key, pos=pos, quat=quat, mocap=True)
        segment = key.split("_")[1]
        if segment in ("thigh","shin"):
            r = .083 if segment=="thigh" else .067
            part(limb,"cloth",tube,(0,0,-.204),(r,.155),NAVY,True)
            if segment == "shin":
                part(limb,"knee",oval,(.033,0,-.024),(.061,.069,.083),BLACK)
                part(limb,"trim",G.mjGEOM_CYLINDER,(0,0,-.27),(.068,.015),SILVER)
        elif segment == "boot":
            part(limb,"upper",oval,(.025,0,-.026),(.112,.06,.055),(.21,.152,.108),True)
            part(limb,"sole",box,(.026,0,-.077),(.105,.058,.013),BLACK,True)
        elif segment == "sleeve":
            part(limb,"shirt",tube,(0,0,-.126),(.065,.105),shirt,True)
            part(limb,"trim",G.mjGEOM_CYLINDER,(0,0,-.18),(.066,.017),vest)
        else:
            part(limb,"shirt",tube,(0,0,-.109),(.055,.105),shirt,True)
            part(limb,"glove",oval,(0,0,-.29),(.050,.047,.085),GLOVE,True)
            part(limb,"cuff",G.mjGEOM_CYLINDER,(0,0,-.227),(.056,.018),BLACK)
