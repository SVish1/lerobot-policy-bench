# lerobot-policy-bench

In this repo I connect [LeRobot](https://github.com/huggingface/lerobot) to my own manipulation task from [bc-manipulation](https://github.com/SVish1/bc-manipulation), so I can train LeRobot policies (ACT, Diffusion Policy, later SmolVLA) on my Franka Panda pick task and compare them with my behavior cloning results on the same held-out seeds.

Every policy (a random baseline, LeRobot checkpoints, hub models) is wrapped so that the eval loop only calls `reset()` and `act(obs)`. The eval loop does not care where a policy came from.

## Pipeline

```
bc-manipulation demos (HDF5, with camera images)
        │  scripts/convert_bc_demos.py
        ▼
LeRobot dataset  (observation.image 224x224, observation.state 11-D, action 4-D, 50 fps)
        │  lerobot-train
        ▼
ACT / Diffusion checkpoint
        │  scripts/run_eval.py --env panda_pick
        ▼
success rate on held-out seeds 1000+ (same seeds as bc-manipulation) + video
```

The dataset only has proprio (7 joints, finger, hand xyz) and the camera image. I left the cube position out on purpose, so a policy has to find the cube from pixels. My BC policies in bc-manipulation get the ground-truth cube position, so this is a harder version of the same task.

## Status

Work in progress. What works right now:

- `scripts/convert_bc_demos.py`: HDF5 demos -> LeRobot dataset (tested with 6 demos, 480 frames)
- training ACT with `lerobot-train` on that dataset (tested with a short CPU run to check the pipeline)
- `bench/panda_pick_env.py`: my PandaPickEnv as a gym-style env with LeRobot observation keys
- `bench/lerobot_policy.py`: adapter that loads any LeRobot checkpoint with its saved pre/post processors
- `scripts/run_eval.py`: runs N episodes on `pusht` or `panda_pick`, saves success rate, return and a video

Next: record ~200 demos with images, train ACT on a GPU, evaluate on 300 seeds.

## Setup

Needs Python 3.12+ and my bc-manipulation repo next to this one (for the Panda env and the demos).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

git clone https://github.com/SVish1/bc-manipulation ../bc-manipulation
export BC_MANIP_ROOT=../bc-manipulation
export MUJOCO_GL=egl   # headless rendering
```

## Run

```bash
# 1. record demos with images (in bc-manipulation)
cd ../bc-manipulation
python expert/collect_demos.py --episodes 400 --noise 0.1 --images --out data/demos_noisy_images.h5
cd ../lerobot-policy-bench

# 2. convert to a LeRobot dataset
python scripts/convert_bc_demos.py --h5 ../bc-manipulation/data/demos_noisy_images.h5

# 3. train ACT
lerobot-train --dataset.repo_id=SVish1/panda_pick_cube --dataset.root=data/panda_pick_cube \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --steps=50000 --batch_size=8 --output_dir=outputs/act_panda

# 4. evaluate on the same 300 held-out seeds as bc-manipulation
python scripts/run_eval.py --env panda_pick --policy outputs/act_panda/checkpoints/last/pretrained_model \
  --name act_panda --episodes 300 --device cuda --video
```

PushT works too, e.g. `python scripts/run_eval.py --policy lerobot/diffusion_pusht --episodes 50 --video`.

Results go to `results/<env>/` as JSON + mp4.

## Results

| Policy | Inputs | Panda pick success (300 seeds) |
|---|---|---|
| Scripted expert (bc-manipulation) | ground-truth state | 59% |
| BC, noise-injected demos (bc-manipulation) | ground-truth state | 67% |
| ACT (this repo) | camera + proprio | coming |

## Notes

- A LeRobot checkpoint is not only weights: the normalization stats live in the saved pre/post processor files next to `model.safetensors`.
- LeRobot policies expect batched observations, so for a single env I add a batch dim of 1.
- `lerobot-train` needs the `training` extra (accelerate), it's in requirements.txt.
