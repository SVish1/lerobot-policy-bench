# lerobot-policy-bench

In this repo I compare different robot learning policies in simulation through one common interface, built on [LeRobot](https://github.com/huggingface/lerobot).

The idea: every policy (a random baseline, my own behavior cloning policy from [bc-manipulation](https://github.com/SVish1/bc-manipulation), pretrained LeRobot checkpoints like Diffusion Policy, ACT or SmolVLA) gets wrapped so that the eval loop only calls `reset()` and `act(obs)`. Then I can run all of them on the same tasks with the same seeds and see how they compare, and how much they change when I change what the policy observes.

## Status

Work in progress. What works right now:

- `bench/policy.py`: the common `Policy` interface
- `bench/lerobot_policy.py`: adapter that loads any LeRobot checkpoint (config + weights + the saved pre/post processors)
- `bench/random_policy.py`: random baseline
- `scripts/run_eval.py`: runs N episodes on PushT, saves success rate, average return and a video of the first episode

## Setup

Needs Python 3.12+. I use a venv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# baseline
python scripts/run_eval.py --policy random --episodes 10 --video

# pretrained diffusion policy from the Hugging Face hub
python scripts/run_eval.py --policy lerobot/diffusion_pusht --episodes 50 --video --device cuda
```

Results go to `results/<env>/` as JSON + mp4.

## Plan

1. Run pretrained LeRobot policies on PushT and get the numbers
2. Fine-tune ACT / Diffusion on a GPU and document the training run
3. Add an adapter for my BC policy from bc-manipulation
4. Move to LIBERO for manipulation tasks
5. Ablations: camera views, image resolution, with/without proprioception

## Results

Coming as I run the experiments.
