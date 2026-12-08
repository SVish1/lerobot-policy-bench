"""Runs one policy on one sim env for N episodes and saves success rate + a video.

Examples:
    python scripts/run_eval.py --policy random --episodes 10
    python scripts/run_eval.py --policy lerobot/diffusion_pusht --episodes 50 --device cuda
    BC_MANIP_ROOT=../bc-manipulation python scripts/run_eval.py --env panda_pick \
        --policy outputs/act_panda/checkpoints/last/pretrained_model --name act_panda --episodes 300
"""

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the PushT env)
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from bench.random_policy import RandomPolicy  # noqa: E402

ENVS = {
    "pusht": dict(id="gym_pusht/PushT-v0", obs_type="pixels_agent_pos", max_episode_steps=300, fps=10),
    # my Franka Panda pick task from bc-manipulation (needs BC_MANIP_ROOT)
    "panda_pick": dict(max_episode_steps=300, fps=50),
}


def make_env(name):
    spec = ENVS[name]
    if name == "panda_pick":
        from bench.panda_pick_env import PandaPickGym

        return PandaPickGym(max_steps=spec["max_episode_steps"])
    return gym.make(
        spec["id"],
        obs_type=spec["obs_type"],
        render_mode="rgb_array",
        max_episode_steps=spec["max_episode_steps"],
    )


def make_policy(name, env, device):
    if name == "random":
        return RandomPolicy(env.action_space)
    # anything else is treated as a LeRobot checkpoint (hub id or local folder)
    from bench.lerobot_policy import LeRobotPolicy

    return LeRobotPolicy(name, device=device)


def run(args):
    spec = ENVS[args.env]
    env = make_env(args.env)
    policy = make_policy(args.policy, env, args.device)

    successes, returns, steps_used = [], [], []
    frames = []
    t0 = time.time()

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        policy.reset()
        done, ep_return, step, success = False, 0.0, 0, False

        while not done:
            action = policy.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += float(reward)
            step += 1
            success = success or bool(info.get("is_success", False))
            done = terminated or truncated
            if ep == 0 and args.video:
                frames.append(env.render())

        successes.append(success)
        returns.append(ep_return)
        steps_used.append(step)
        print(f"ep {ep:3d}  success={success}  return={ep_return:.2f}  steps={step}")

    env.close()

    result = {
        "policy": policy.name,
        "checkpoint": args.policy,
        "env": args.env,
        "episodes": args.episodes,
        "seed": args.seed,
        "success_rate": float(np.mean(successes)),
        "avg_return": float(np.mean(returns)),
        "avg_steps": float(np.mean(steps_used)),
        "wall_time_s": round(time.time() - t0, 1),
    }
    print(json.dumps(result, indent=2))

    out_dir = Path(args.out) / args.env
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.name or args.policy.replace("/", "_")
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2))

    if args.video and frames:
        import imageio

        imageio.mimsave(out_dir / f"{tag}_ep0.mp4", frames, fps=spec["fps"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="random", help="'random' or a LeRobot checkpoint path / hub id")
    p.add_argument("--env", default="pusht", choices=list(ENVS))
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--video", action="store_true")
    p.add_argument("--out", default="results")
    p.add_argument("--name", default="", help="file name for the results (default: from --policy)")
    run(p.parse_args())
