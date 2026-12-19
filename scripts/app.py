"""Start the inventory-drone UI in the browser.

    uv run python scripts/app.py                 # opens http://127.0.0.1:8765/
    uv run python scripts/app.py --port 9000 --no-browser --seed 3

Generate warehouses, speak or type a task (GreenPT; key GREEN_PT_API_KEY in .env), watch the LLM mission,
pause to see the world model's next 5 s. Runs headless (offscreen rendering), so it also works over SSH
with port forwarding (Linux without a display: MUJOCO_GL=egl).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ui.app import App  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    App().run(args.port, not args.no_browser,
              dict(seed=args.seed, rows=3, bays=5, workers=2, forklifts=1, episode=args.seed))


if __name__ == "__main__":
    main()
