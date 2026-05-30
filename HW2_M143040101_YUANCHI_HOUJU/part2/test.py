#!/usr/bin/env python3
"""
test.py — Evaluate the trained PPO drone model in Gazebo
=========================================================
Usage:
    python3 test.py                              # 10 episodes, default model
    python3 test.py --episodes 5
    python3 test.py --model ./models/ppo_drone_final.zip

Loads the trained model, runs N episodes in Gazebo, and prints
per-episode results with a final success rate summary.
"""

import argparse
import os
import numpy as np
from stable_baselines3 import PPO
from drone_env import DroneEnv


def parse_args():
    p = argparse.ArgumentParser(description="Test trained PPO drone agent")
    p.add_argument("--model",    type=str, default="./models/ppo_drone_final.zip")
    p.add_argument("--episodes", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print("  -> Run python3 train.py first")
        return

    print(f"[Info] Loading model: {args.model}")
    model = PPO.load(args.model)
    print("[Info] Model loaded successfully\n")

    env     = DroneEnv()
    results = []

    print("─" * 60)
    print(f"  Running {args.episodes} test episodes (deterministic policy)")
    print("─" * 60)

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        total_r = 0.0
        steps   = 0
        done    = False
        info    = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, trunc, info = env.step(action)
            total_r += r
            steps   += 1
            done = done or trunc

        res     = info.get("result", "unknown")
        success = res == "success"
        d_final = float(np.linalg.norm(env._pos - env._goal))
        results.append((res, success, total_r, steps, d_final))

        icon = "✓" if success else "✗"
        print(f"  Ep {ep:2d}/{args.episodes}  {icon}  {res:<13s} "
              f"reward={total_r:7.2f}  steps={steps:4d}  final_dist={d_final:.2f}m")

    env.close()

    # Summary statistics
    n      = len(results)
    n_succ = sum(1 for r in results if r[1])
    avg_r  = sum(r[2] for r in results) / n
    avg_s  = sum(r[3] for r in results) / n
    avg_d  = sum(r[4] for r in results) / n

    print("\n" + "=" * 60)
    print(f"  Test Summary ({n} episodes)")
    print(f"  Success rate  : {100*n_succ/n:.1f}%  ({n_succ}/{n})")
    print(f"  Avg reward    : {avg_r:.2f}")
    print(f"  Avg steps     : {avg_s:.1f}")
    print(f"  Avg final dist: {avg_d:.2f}m")
    print("  Result breakdown:")
    breakdown = {}
    for r in results:
        breakdown[r[0]] = breakdown.get(r[0], 0) + 1
    for k, v in sorted(breakdown.items()):
        print(f"    {k:<15s}: {v}")
    print("=" * 60)


if __name__ == "__main__":
    main()
