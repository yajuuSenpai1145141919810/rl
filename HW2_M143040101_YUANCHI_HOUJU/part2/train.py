#!/usr/bin/env python3
"""
train.py — PPO Training for NSYSU Drone (Task B: Random Target Navigation)
===========================================================================
Usage:
    python3 train.py

Outputs:
    ./logs/monitor.csv           <- episode log (used by plot_curve.py)
    ./models/ppo_drone_final.zip <- final trained model
    ./logs/checkpoints/          <- checkpoints every 5000 steps
"""

import os
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from drone_env import DroneEnv

LOG_DIR   = "./logs/"
MODEL_DIR = "./models/"
CKPT_DIR  = "./logs/checkpoints/"
for d in (LOG_DIR, MODEL_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)

TOTAL_STEPS = 18_000   # ~34 min at FPS≈2 (0.1s/step + reset overhead)


class VerboseCallback(BaseCallback):
    """Prints training progress every N steps with episode statistics."""

    def __init__(self, log_every=500):
        super().__init__()
        self._every  = log_every
        self._t0     = time.time()
        self._counts = {}   # result type -> count
        self._ep_r   = []   # episode rewards history
        self._ep_len = []   # episode lengths history

    def _on_step(self):
        # Collect episode info from Monitor wrapper
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep_r.append(info["episode"]["r"])
                self._ep_len.append(info["episode"]["l"])
            if "result" in info:
                self._counts[info["result"]] = self._counts.get(info["result"], 0) + 1

        if self.num_timesteps % self._every == 0:
            elapsed = time.time() - self._t0
            pct     = 100 * self.num_timesteps / TOTAL_STEPS
            eta     = elapsed / max(self.num_timesteps, 1) * (TOTAL_STEPS - self.num_timesteps)
            avg_r   = sum(self._ep_r[-20:])   / max(len(self._ep_r[-20:]),   1)
            avg_l   = sum(self._ep_len[-20:]) / max(len(self._ep_len[-20:]), 1)
            n_succ  = self._counts.get("success", 0)
            n_total = sum(self._counts.values())
            sr      = 100 * n_succ / max(n_total, 1)
            dist    = "  ".join(f"{k}:{v}" for k, v in sorted(self._counts.items()))
            print(
                f"\n{'─'*68}"
                f"\n[{pct:5.1f}%] steps={self.num_timesteps:6d}  "
                f"elapsed={elapsed/60:.1f}min  ETA={eta/60:.1f}min"
                f"\n  episodes={n_total}  success_rate={sr:.1f}%  "
                f"avg_reward(last20)={avg_r:7.2f}  avg_len={avg_l:.0f}"
                f"\n  results: {dist if dist else 'none yet'}"
            )
        return True


def make_env():
    return Monitor(DroneEnv(), LOG_DIR)


def main():
    print("=" * 68)
    print("  NSYSU Drone PPO Training — Task B: Random Target Navigation")
    print(f"  total_steps = {TOTAL_STEPS:,}   work_range = ±8m")
    print("=" * 68)

    env = DummyVecEnv([make_env])

    # PPO hyperparameters
    model = PPO(
        "MlpPolicy", env,
        learning_rate   = 3e-4,
        n_steps         = 512,    # Rollout buffer length
        batch_size      = 64,
        n_epochs        = 10,
        gamma           = 0.99,   # Discount factor
        gae_lambda      = 0.95,
        clip_range      = 0.2,
        ent_coef        = 0.01,   # Entropy bonus for exploration
        vf_coef         = 0.5,
        max_grad_norm   = 0.5,
        policy_kwargs   = dict(net_arch=[128, 128]),  # 2-layer MLP
        verbose         = 0,
        tensorboard_log = LOG_DIR,
    )

    ckpt_cb    = CheckpointCallback(save_freq=5_000, save_path=CKPT_DIR,
                                     name_prefix="ppo_drone", verbose=0)
    verbose_cb = VerboseCallback(log_every=500)

    t0 = time.time()
    try:
        model.learn(total_timesteps=TOTAL_STEPS,
                    callback=[ckpt_cb, verbose_cb],
                    reset_num_timesteps=True,
                    tb_log_name="ppo_drone")
    except KeyboardInterrupt:
        print("\n[!] Interrupted — saving current model...")
    finally:
        # Always save model, even if interrupted
        save_path = os.path.join(MODEL_DIR, "ppo_drone_final")
        model.save(save_path)
        print(f"\n{'='*68}")
        print(f"  Training finished in {(time.time()-t0)/60:.1f} min")
        print(f"  Model saved -> {save_path}.zip")
        print(f"  Plot curve : python3 plot_curve.py")
        print("=" * 68)


if __name__ == "__main__":
    main()
