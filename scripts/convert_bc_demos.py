"""Converts demos from my bc-manipulation project (HDF5) into a LeRobot dataset,
so I can train LeRobot policies (ACT, Diffusion, SmolVLA) on my own Panda pick task.

The demos have to be recorded with images first (in bc-manipulation):
    python expert/collect_demos.py --noise 0.1 --images --out data/demos_noisy_images.h5

Then:
    python scripts/convert_bc_demos.py --h5 ../bc-manipulation/data/demos_noisy_images.h5

What goes into the dataset:
- observation.image : 224x224 front camera
- observation.state : 11-D proprio (7 joints, finger, hand xyz)
  -> I leave out the cube position on purpose. The policy has to find the cube
     from pixels, same rule as the VLA harness in bc-manipulation.
- action            : 4-D [dx, dy, dz, grip], the expert's clean action
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

PROPRIO_DIM = 11
FPS = 50  # env step = 10 physics substeps x 0.002 s

FEATURES = {
    "observation.image": {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (PROPRIO_DIM,),
        "names": ["j1", "j2", "j3", "j4", "j5", "j6", "j7", "finger", "hand_x", "hand_y", "hand_z"],
    },
    "action": {
        "dtype": "float32",
        "shape": (4,),
        "names": ["dx", "dy", "dz", "grip"],
    },
}


def main(args):
    out = Path(args.root)
    if out.exists():
        raise SystemExit(f"{out} already exists, delete it or pick another --root")

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=FPS,
        features=FEATURES,
        root=out,
        robot_type="franka_panda",
        use_videos=True,
    )

    with h5py.File(args.h5, "r") as f:
        task = str(f.attrs.get("instruction", "pick up the cube"))
        episodes = sorted(k for k in f.keys() if k.startswith("ep_"))
        if args.max_episodes:
            episodes = episodes[: args.max_episodes]
        if "images" not in f[episodes[0]]:
            raise SystemExit("no images in this file, record the demos with --images")

        n_frames = 0
        for name in episodes:
            g = f[name]
            obs, actions, images = g["obs"][:], g["actions"][:], g["images"][:]
            for t in range(len(actions)):
                ds.add_frame(
                    {
                        "observation.image": images[t],
                        "observation.state": obs[t, :PROPRIO_DIM].astype(np.float32),
                        "action": actions[t].astype(np.float32),
                        "task": task,
                    }
                )
            ds.save_episode()
            n_frames += len(actions)
            print(f"{name}: {len(actions)} frames")

    ds.finalize()
    print(f"\n{len(episodes)} episodes, {n_frames} frames -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True, help="demos recorded with --images in bc-manipulation")
    p.add_argument("--repo-id", default="SVish1/panda_pick_cube")
    p.add_argument("--root", default="data/panda_pick_cube")
    p.add_argument("--max-episodes", type=int, default=0)
    main(p.parse_args())
