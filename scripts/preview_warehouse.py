"""Render a showroom still and optional short 3D replay without an OpenGL context."""
import argparse
from pathlib import Path
import sys

import mujoco
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envgen.warehouse import WarehouseConfig, generate
from sim.crazyflie import HOVER_KEY
from sim.preview import preview
from sim.traffic import TrafficRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "showcase")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    warehouse = generate(args.seed, WarehouseConfig(realistic=True, dynamic=True, showcase=True,
                                                   n_levels=6, aisle_width=2.8, end_clearance=3.))
    model = warehouse.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOVER_KEY).id)
    traffic = TrafficRuntime(model, data, warehouse.semantic_map)
    textures = warehouse.label_images | warehouse.sign_images

    def shot(width, eye, target):
        mujoco.mj_forward(model,data)
        return Image.fromarray(preview(model,data,eye,target,textures,width,width*9//16,42))

    eye, target = [7.6,.68,1.45], [1.9,1.60,1.03]
    traffic.advance(7.5)
    still = shot(2560,eye,target).resize((1280,720),Image.Resampling.LANCZOS)
    still.save(args.out / "Warehouse.png")
    print(args.out / "Warehouse.png", flush=True)
    if args.gif:
        traffic.reset(args.seed)
        traffic.advance(3.5)
        frames = []
        for i in range(90):
            # Third-person inspection dolly. The drone stays at the hover keyframe.
            camera = [eye[0]-.009*i, eye[1]+.002*i, eye[2]+.002*i]
            frame = shot(704,camera,target)
            frames.append(frame.convert("P",palette=Image.Palette.ADAPTIVE))
            traffic.advance(.08)
        frames[0].save(args.out / "Warehouse.gif",save_all=True,append_images=frames[1:],
                       duration=80,loop=0,optimize=False)
        print(args.out / "Warehouse.gif")


if __name__ == "__main__":
    main()
