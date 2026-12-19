# ShelfScout simulation handoff

The simulator provides observed NPC states, a static public map and separate supervised targets.
The model team can train from the NPZ files with NumPy alone. The MuJoCo adapter and the
offline generator run the same 50 Hz policy and expose 10 Hz observations.

## Generate a sample

From the repository root, with the locked environment installed, run

```bash
uv run python scripts/generate_traffic_dataset.py --layouts 10 --episodes 3 --seconds 60 --stride 2 --out outputs/new_dataset
uv run python scripts/generate_warehouse.py --dynamic --seed 0 --traffic-seconds 45 --geometry-only
```

Choose an empty dataset directory. The first command varies the aisle width, rack count,
bay count, worker count and forklift count. It splits layouts and episode seeds before windowing.
The second command produces an independent smoke-test scene and a schematic replay. To see the
3D viewer on a machine with a display, omit `--geometry-only`. The drone stays at its start pose.

## Training handoff

Read `manifest.json` for file paths, the configuration of each episode and ordered feature names.
The layout and episode seeds are replay metadata. Train only on files under `train/`, fit scalers on
valid training entries only and reserve `test/` for final evaluation. Overlapping windows from a
single episode are correlated. Report the layout and episode counts alongside the window count.

```python
from pathlib import Path
import numpy as np

root = Path("outputs/new_dataset")
with np.load(next((root / "train").glob("*.npz")), allow_pickle=False) as batch:
    x, valid = batch["history"], batch["agent_mask"]
    y = batch["future"]
    lift_valid = batch["lift_mask"]
    intent, intent_valid = batch["next_intention"], batch["intention_mask"]
    print(x.shape, y.shape)
```

| Array | Shape | Meaning |
| --- | --- | --- |
| history | B × N × 20 × 25 | Observations ending at the current frame |
| agent_mask | B × N | True for real actors, false for padding |
| future | B × N × 50 × 6 | One observed future per actor from +0.1 to +5.0 s |
| lift_mask | B × N | True for forklifts only |
| next_intention | B × N | Class ID for the first different sampled behaviour within 5 s |
| intention_mask | B × N | False for padding or no observed change, with target −1 |
| history_end_frame | B | Index of the final history frame, starting at frame 0 |

B is the number of windows in a file. N is the maximum actor count in the dataset.
The predictor supplies the five possible futures and probabilities. Each training target is
one realized path in world coordinates with x, y, vx, vy, yaw and fork height. Use metres,
seconds and radians. Use a wrapped heading error, mask padded actors and exclude humans
from fork losses. The nine intention classes can be imbalanced. Inspect counts per class
and use per-class recall in addition to aggregate accuracy.

The 25 input features are ordered in the manifest. The nearest shelf is the closest point
on a rack footprint. Direction is a world-frame unit vector. North and south gaps are signed
distances to the closest aisle's side lines extended through the end corridors. Intersection
distance uses the nearest aisle entry or exit node. Neighbour features are nearest-other
position and velocity minus ego, with zeros and a false presence bit for a lone actor.
Human lift values are zero. The simulator calls humans `worker` and encodes them with
`is_forklift = 0`.

## Online input

Supply 20 consecutive 10 Hz frames from `traffic.observe()` and the public `layout.json`
to `sim.world_data.live_history(frames, layout)`. It returns history shaped (1, N, 20, 25),
both actor and lift masks, actor IDs and the last observation timestamp (stamp). IDs and stamp are metadata.
For the MPPI controller, see the NumPy-only controller_predictions adapter in sim/prediction_bridge.py.
The function aligns reordered actors and rejects missing frames. Reset the frame buffer
on episode changes. The model never needs the private semantic map, policy phase, goal,
route, future, random seed or intention labels.

## Simulator behaviour

| ID | Name | Action |
| --- | --- | --- |
| 0 | forward | Travel along a rack or dock connection |
| 1 | reverse | Forklift backs out from a shelf to the aisle centre |
| 2 | cross_aisle | Travel between aisle entrances or exits |
| 3 | approach_shelf | Turn toward a rack and move to working distance |
| 4 | stationary | Wait, yield or pause between operations |
| 5 | raise_forks | Raise the fork centre from 0.12 to 1.05 m |
| 6 | lower_forks | Return forks to travel height |
| 7 | inspect_shelf | Worker pauses at the rack for a simulated inspection |
| 8 | depart | Worker returns to the centreline |

Turning belongs to the intended travel action. Workers sometimes change destination at
waypoints. Actors yield to one another using circular footprints and ignore the drone.
Forklift tines are separate collision bodies. The jobs simulate motion only. No packages
are transferred. Congestion can delay jobs, and completion within a fixed horizon is not guaranteed.
The private JSONL records current actions and routes. The NPZ generator derives next-action
labels retrospectively from sampled transitions.

## Inventory demonstration

Dynamic aisles include public names and product prefixes. For a Bathroom mission,
select the Bathroom aisle in the public map and navigate using its waypoint IDs.
Pass barcode strings actually decoded in that aisle to
`envgen.catalogue.count_scans(codes, aisle).get("sink", 0)`.
The prefix identifies the family and the complete eight-digit string identifies one
package. Two faces can show the same package. Duplicate reads count once. Preserve leading
zeros. A complete inventory count requires camera coverage and successful decoding.
The replay shows NPC traffic only. It contains no autonomous flight or predicted paths.
