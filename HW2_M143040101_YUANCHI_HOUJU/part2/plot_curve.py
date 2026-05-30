import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


log_dir  = "./logs/"
log_file = os.path.join(log_dir, "monitor.csv")

if not os.path.exists(log_file):
    print(f"[ERROR] Log file not found: {log_file}")
    print("Please run train.py first to generate monitor.csv")
    exit()

# SB3 Monitor prepends a comment line — skip it with skiprows=1
df = pd.read_csv(log_file, skiprows=1)

rewards  = df['r'].values
episodes = np.arange(len(rewards)) + 1

# Smoothed curve
window_size = 20
if len(rewards) >= window_size:
    rolling_rewards = pd.Series(rewards).rolling(window=window_size, min_periods=1).mean().values
else:
    rolling_rewards = rewards

plt.figure(figsize=(10, 6))
plt.plot(episodes, rewards,         color='#A0C4FF', alpha=0.4,  linewidth=1,   label='Raw Episode Reward')
plt.plot(episodes, rolling_rewards, color='#002060', alpha=1.0,  linewidth=2.5, label=f'Moving Average (w={window_size})')

plt.title('PPO Agent Training Convergence Curve (Task B - Random Navigation)',
          fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Training Episodes', fontsize=12, fontweight='bold')
plt.ylabel('Total Episode Reward', fontsize=12, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='lower right', fontsize=11)
plt.tight_layout()

output_path = os.path.join(log_dir, "training_curve.png")
plt.savefig(output_path, dpi=300)
print(f"[Success] Training curve saved to: {output_path}")

plt.show()
