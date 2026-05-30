# HW2 — NSYSU Drone RL (Task B: Random Target Navigation)

## Environment
- Host OS: Windows 11 + Ubuntu 22.04 (WSL2)
- Docker: nsysu_drone_vnc
- ROS 2 Iron + Gazebo Classic
- Python 3.10, stable-baselines3 2.3.2, gymnasium 0.29.1

---

## Folder Structure
```
part2/
├── drone_env.py        # Gym environment
├── train.py            # Training script
├── test.py             # Test script
├── plot_curve.py       # Plot training curve
├── models/
│   └── ppo_drone_final.zip   # Trained model
└── logs/
    ├── monitor.csv           # Training log
    └── training_curve.png    # Training curve image
```

---

## Step 1 — Prepare files on Windows

Create the folder `C:\part2\` with the structure above.

---

## Step 2 — Launch Docker container

Open **Ubuntu 22.04**, run:
```bash
cd ~/Assignment2
GPU_ID=0 ./run_docker.sh
```

---

## Step 3 — Install dependencies (inside Docker)

In the **same Ubuntu terminal** (connected to Docker), run:
```bash
apt update
apt install -y python3-pip nano
pip3 install --force-reinstall --no-cache-dir \
    gymnasium==0.29.1 \
    stable-baselines3==2.3.2 \
    numpy==1.26.4
pip3 install tensorboard
```

---

## Step 4 — Copy files into Docker

Open a **second Ubuntu terminal**, run:
```bash
docker cp /mnt/c/part2 nsysu_drone_vnc:/ros2_ws/
```

---

## Step 5 — Open TurboVNC

1. Open **TurboVNC Viewer**
2. Connect to the VNC server
3. Password: `nsysudrone`

---

## Step 6 — Launch Gazebo simulator

Inside TurboVNC, open a terminal and run:
```bash
launch_drone
```
Wait until Gazebo and RViz are fully loaded.

---

## Step 7 — Run training / test / plot

Open a **new terminal** inside TurboVNC:
```bash
cd /ros2_ws/part2
```

Then choose one of:

```bash
# Train the PPO agent (~34 min, 18000 steps)
python3 train.py

# Test the trained model (10 episodes)
python3 test.py

# Plot training curve → saves to logs/training_curve.png
python3 plot_curve.py
```

> **Note:** `train.py` saves the model automatically when finished or interrupted (Ctrl+C).
> Checkpoints are saved every 5000 steps in `logs/checkpoints/`.

---

## Step 8 — Copy results back to Windows

In an Ubuntu terminal (outside Docker), run:
```bash
# Copy trained model
docker cp nsysu_drone_vnc:/ros2_ws/part2/models/ppo_drone_final.zip /mnt/c/part2/models/

# Copy training curve image
docker cp nsysu_drone_vnc:/ros2_ws/part2/logs/training_curve.png /mnt/c/part2/logs/

# Copy training log (for plot_curve.py)
docker cp nsysu_drone_vnc:/ros2_ws/part2/logs/monitor.csv /mnt/c/part2/logs/
```

---

## MDP Summary

| Item | Value |
|------|-------|
| State S | `[x, y, z, gx, gy, gz, vx, vy, vz]` (9-dim) |
| Action A | `[vx, vy, vz]` continuous [-1, 1] |
| Reward R | Progress shaping + arrival bonus (+50) |
| Gamma γ | 0.99 |
| Max steps | 200 per episode |
| Goal radius | 0.6 m |
