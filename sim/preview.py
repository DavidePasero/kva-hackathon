"""CPU inspection views of compiled geometry. Independent of the onboard camera pipeline."""
import math

import cv2
import mujoco
import numpy as np


def preview(model, data, eye, target, textures, width=960, height=540, fovy=48):
    """Use MuJoCo intersections and simple studio shading to inspect the actual poses."""
    eye = np.array(eye, dtype=float)
    forward = np.asarray(target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.,0.,1.])
    right /= np.linalg.norm(right)
    up = np.cross(right,forward)
    j,i = np.indices((height,width),dtype=float)
    scale = 2*math.tan(math.radians(fovy/2))/height
    rays = (forward + (i.ravel()[:,None]+.5-width/2)*scale*right +
            (height/2-j.ravel()[:,None]-.5)*scale*up)
    n = width*height
    ids, dist, normal = np.empty(n,np.int32), np.empty(n), np.empty((n,3))
    mujoco.mj_multiRay(model,data,eye,rays.ravel(),None,True,-1,ids,dist,normal.ravel(),n,100.)
    xyz = eye+dist[:,None]*rays
    colors = model.geom_rgba[:,:3].copy()
    mat = model.geom_matid
    colors[mat>=0] = model.mat_rgba[mat[mat>=0],:3]
    color = colors[ids]
    order = np.argsort(ids,kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(ids[order]))+1):
        gid = ids[group[0]]
        if gid < 0:
            continue
        name = model.geom(gid).name
        if name == "floor":
            x,y = xyz[group,:2].T
            grain = .006*np.sin(13*x+29*y) + .006*np.cos(15*y-11*x)
            color[group] = np.array([.50,.52,.535]) + grain[:,None]
        if name.startswith("fixture_lens"):
            color[group] = 1.6
        if name.startswith(("label_","sign_")):
            key = model.material(mat[gid]).name
            texture = textures.get("tex_"+key[4:] if key.startswith("mat_") else key.replace("signmat_","signtex_"))
            if texture is None:
                continue
            local = (xyz[group]-data.geom_xpos[gid]) @ data.geom_xmat[gid].reshape(3,3)
            uv = .5 + local[:,:2] / (2*model.geom_size[gid,:2])
            h,w = texture.shape[:2]
            u = np.clip((uv[:,0]*w).astype(int),0,w-1)
            v = np.clip(((1-uv[:,1])*h).astype(int),0,h-1)
            color[group] = texture[v,u]/255
    # Screen-space contact shading with depth rejection across foreground silhouettes.
    depth = dist.reshape(height,width).astype(np.float32)
    occ = np.zeros_like(depth)
    for radius in (3,9,23):
        avg = cv2.GaussianBlur(depth,(0,0),radius*width/960)
        occ += np.clip((depth-avg)/(.024*radius+.001),0,1)*.058
    light = (.67 + .31*np.maximum(normal @ [-.38,-.46,.8],0) +
             .23*np.maximum(normal @ [.65,.45,.6],0) + .1*abs(normal @ forward))
    color *= (light*(1-occ.ravel()))[:,None]
    color[ids < 0] = (.71,.81,.88)
    return (np.clip(color.reshape(height,width,3),0,1)*255).astype(np.uint8)
