"""Generate NPC data, train the world model, evaluate it on unseen warehouses.

    uv run python scripts/train_world_model.py                     # full run (~minutes on a laptop)
    uv run python scripts/train_world_model.py --quick             # small smoke run
    uv run python scripts/train_world_model.py --eval-only         # re-evaluate the saved model

Writes outputs/world_model/: data/{train,val,test}.npz + meta.json (regenerated only if
missing), model.pt (checkpoint for worldmodel.WorldModel.load), metrics.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from worldmodel import dataset  # noqa: E402
from worldmodel.predictor import WorldModel, default_device  # noqa: E402
from worldmodel.train import evaluate, train  # noqa: E402


def table(res):
    rows = []
    for kind in ("all", "worker", "forklift"):
        r = res[kind]
        m = r["model"]
        rows.append(f"{kind:9s} n={r['samples']:6d} | model ADE {m['ade']:.2f} FDE {m['fde']:.2f} "
                    f"minADE5 {m['min_ade']:.2f} minFDE5 {m['min_fde']:.2f} | const-vel ADE "
                    f"{r['constant_velocity']['ade']:.2f} FDE {r['constant_velocity']['fde']:.2f} | static ADE "
                    f"{r['static']['ade']:.2f} FDE {r['static']['fde']:.2f}")
    i = res["intention"]
    rows.append(f"next intention: accuracy {i['accuracy']:.3f} (majority class {i['majority_baseline']:.3f}, n={i['n']})")
    rows.append(f"mode calibration ECE {res['all']['model']['mode_ece']:.3f}, top mode is best "
                f"{res['all']['model']['top_mode_is_best']:.2f}; latency {res['latency_ms_8_npcs_cpu']:.1f} ms "
                f"for 8 NPCs on CPU")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "world_model")
    ap.add_argument("--layouts", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny dataset and 3 epochs")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.layouts, a.episodes, a.seconds, a.epochs = 8, 1, 60.0, 3
    data_dir = a.out / "data"
    if not (data_dir / "test.npz").exists():
        print("generating data ->", data_dir)
        dataset.generate(data_dir, seed=a.seed, layouts=a.layouts, episodes=a.episodes, seconds=a.seconds)
    test = dataset.load(data_dir, "test")
    if a.eval_only:
        wm = WorldModel.load(a.out / "model.pt")
    else:
        tr, va = dataset.load(data_dir, "train"), dataset.load(data_dir, "val")
        print(f"training on {len(tr['history'])} agent windows ({a.device})")
        net, hist = train(tr, va, epochs=a.epochs, device=a.device, seed=a.seed)
        wm = WorldModel(net, "cpu", meta=dict(hz=10, data=json.loads((data_dir / "meta.json").read_text())
                                              | {"episodes": "see data/meta.json"}, history=hist))
        wm.save(a.out / "model.pt")
        print("saved", a.out / "model.pt")
    res = evaluate(wm, test)
    (a.out / "metrics.json").write_text(json.dumps(res, indent=1))
    print("\nTEST (unseen warehouse layouts, unseen episodes)\n" + table(res))


if __name__ == "__main__":
    main()
