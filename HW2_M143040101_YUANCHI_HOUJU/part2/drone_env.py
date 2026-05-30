#!/usr/bin/env python3
"""
drone_env.py — NSYSU Drone RL Environment (Task B: Random Target Navigation)
=============================================================================
Key design decisions:
  - Wall is at ±10m (from world file); safe working range set to ±8m
  - Goal is generated relative to current position (1~4m away)
  - No homing on reset — avoids getting stuck near obstacles
  - Boundary pushback: forces drone toward center near ±7m edge
  - Height guard: hardware-level vz override prevents crash/ceiling
  - Reward: progress shaping + arrival bonus + altitude penalty
"""

import math
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import rclpy
from geometry_msgs.msg import Twist, Pose
from std_msgs.msg import Empty

# ── World constants (from playground.world) ──────────────────────────────────
SAFE_RANGE = 8.0   # Working boundary (real wall at ±10m)
GOAL_MIN   = 1.0   # Minimum goal distance from current position
GOAL_MAX   = 4.0   # Maximum goal distance from current position

TARGET_Z   = 1.5   # Ideal cruising altitude (m)
Z_MIN_OK   = 0.8   # Below this: altitude too low
Z_MAX_OK   = 2.0   # Above this: altitude too high
CRASH_Z    = 0.15  # Episode terminates if drone hits floor
CEIL_Z     = 2.4   # Episode terminates if drone hits ceiling

MAX_VH     = 0.45  # Max horizontal velocity command (m/s)
MAX_VZ     = 0.25  # Max vertical velocity command (m/s)
GOAL_R     = 0.6   # Success radius (m)
MAX_STEPS  = 200   # Max steps per episode (~20s at 10Hz)


class DroneEnv(gym.Env):
    """
    Gymnasium-compatible environment for NSYSU quadrotor navigation.

    Observation (9-dim):
        [x, y, z, gx, gy, gz, vx, vy, vz]
        - drone absolute position, goal absolute position, drone velocity

    Action (3-dim, continuous [-1, 1]):
        [vx_cmd, vy_cmd, vz_cmd]
        - scaled to ±0.45 m/s horizontal, ±0.25 m/s vertical
        - yaw is locked to 0 to prevent spinning tilt
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.observation_space = spaces.Box(-15., 15., shape=(9,), dtype=np.float32)
        self.action_space      = spaces.Box(-1.,  1.,  shape=(3,), dtype=np.float32)

        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node("drone_env_node")

        # ROS 2 publishers
        self._pub_cmd   = self._node.create_publisher(Twist, "/simple_drone/cmd_vel", 10)
        self._pub_take  = self._node.create_publisher(Empty, "/simple_drone/takeoff", 10)
        self._pub_reset = self._node.create_publisher(Empty, "/simple_drone/reset",   10)

        # ROS 2 subscribers
        self._node.create_subscription(Pose,  "/simple_drone/gt_pose", self._cb_pose, 10)
        self._node.create_subscription(Twist, "/simple_drone/gt_vel",  self._cb_vel,  10)

        # Internal state
        self._pos       = np.zeros(3)
        self._vel       = np.zeros(3)
        self._goal      = np.array([2.0, 0.0, TARGET_Z])
        self._step      = 0
        self._prev_dist = None
        self._first     = True   # Flag for first-time takeoff

    # ── ROS 2 callbacks ───────────────────────────────────────────────────────
    def _cb_pose(self, m):
        self._pos[:] = m.position.x, m.position.y, m.position.z

    def _cb_vel(self, m):
        self._vel[:] = m.linear.x, m.linear.y, m.linear.z

    def _spin(self, n=4):
        """Process ROS 2 callbacks."""
        for _ in range(n):
            rclpy.spin_once(self._node, timeout_sec=0.02)

    def _send(self, vx, vy, vz):
        """Publish velocity command to drone."""
        t = Twist()
        t.linear.x, t.linear.y, t.linear.z = float(vx), float(vy), float(vz)
        t.angular.z = 0.0   # Yaw locked — prevents spinning-induced tilt
        self._pub_cmd.publish(t)

    def _stop(self, n=4):
        """Send zero velocity to stop the drone."""
        for _ in range(n):
            self._send(0, 0, 0); self._spin(2); time.sleep(0.04)

    # ── Gymnasium API ─────────────────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)

        self._stop()

        # Send reset signal (stabilizes drone orientation, does NOT reset position)
        self._pub_reset.publish(Empty())
        time.sleep(0.5); self._spin(8)

        if self._first:
            # First episode: send takeoff command and wait for liftoff
            self._pub_take.publish(Empty())
            time.sleep(2.5); self._spin(20)
            for _ in range(40):
                self._spin(3); time.sleep(0.1)
                if self._pos[2] > 0.4: break
            self._first = False
        else:
            # Subsequent episodes: re-takeoff only if drone has landed
            if self._pos[2] < 0.3:
                self._pub_take.publish(Empty())
                time.sleep(2.0); self._spin(12)
                for _ in range(25):
                    self._spin(3); time.sleep(0.1)
                    if self._pos[2] > 0.4: break

        # Correct altitude if drone is too high after reset
        for _ in range(25):
            if self._pos[2] <= 1.8: break
            self._send(0, 0, -0.2); self._spin(3); time.sleep(0.1)
        self._stop()

        # Clamp current position to safe range to avoid invalid goal generation
        cx = float(np.clip(self._pos[0], -SAFE_RANGE + 1, SAFE_RANGE - 1))
        cy = float(np.clip(self._pos[1], -SAFE_RANGE + 1, SAFE_RANGE - 1))

        # Generate goal relative to current position, clamped within safe range
        ang  = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(GOAL_MIN, GOAL_MAX)
        gx   = float(np.clip(cx + dist * math.cos(ang), -(SAFE_RANGE - 1), SAFE_RANGE - 1))
        gy   = float(np.clip(cy + dist * math.sin(ang), -(SAFE_RANGE - 1), SAFE_RANGE - 1))
        gz   = float(rng.uniform(1.2, 1.8))
        self._goal = np.array([gx, gy, gz])

        self._step      = 0
        self._prev_dist = float(np.linalg.norm(self._pos - self._goal))
        print(f"[ENV] pos=({self._pos[0]:+.1f},{self._pos[1]:+.1f},{self._pos[2]:.2f}) "
              f"goal=({gx:+.1f},{gy:+.1f},{gz:.1f}) dist={self._prev_dist:.1f}m")
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1., 1.)
        px, py = self._pos[0], self._pos[1]
        ax, ay = float(action[0]), float(action[1])

        # Boundary pushback: override action to push drone toward center near edges
        if px >  (SAFE_RANGE - 1) and ax > 0: ax = -0.6
        if px < -(SAFE_RANGE - 1) and ax < 0: ax =  0.6
        if py >  (SAFE_RANGE - 1) and ay > 0: ay = -0.6
        if py < -(SAFE_RANGE - 1) and ay < 0: ay =  0.6

        # Altitude guard: hardware-level vz override (PPO output is ignored)
        z = self._pos[2]
        if   z > Z_MAX_OK:  vz = -0.20                                          # Force descent
        elif z > 1.85:      vz = float(np.clip(action[2]*MAX_VZ, -MAX_VZ, 0.0)) # Limit upward
        elif z < 0.5:       vz =  0.25                                          # Force ascent
        elif z < Z_MIN_OK:  vz = float(np.clip(action[2]*MAX_VZ, 0.05, MAX_VZ)) # Limit downward
        else:               vz = float(action[2] * MAX_VZ)                      # Normal control

        self._send(np.clip(ax*MAX_VH, -MAX_VH, MAX_VH),
                   np.clip(ay*MAX_VH, -MAX_VH, MAX_VH), vz)
        time.sleep(0.1); self._spin(4)
        self._step += 1

        obs  = self._get_obs()
        r    = self._reward()
        done, info = self._done()
        return obs, r, done, False, info

    def close(self):
        try:
            self._stop(); self._node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()

    # ── Observation ───────────────────────────────────────────────────────────
    def _get_obs(self):
        """Returns 9-dim observation: [drone_pos, goal_pos, drone_vel]."""
        return np.array([
            self._pos[0], self._pos[1], self._pos[2],    # Drone position
            self._goal[0], self._goal[1], self._goal[2], # Goal position
            float(np.clip(self._vel[0], -3, 3)),         # Velocity x
            float(np.clip(self._vel[1], -3, 3)),         # Velocity y
            float(np.clip(self._vel[2], -3, 3)),         # Velocity z
        ], dtype=np.float32)

    # ── Reward ────────────────────────────────────────────────────────────────
    def _reward(self):
        """
        Reward function design:
          - Arrival bonus (+50): strong incentive to reach goal
          - Progress shaping: reward proportional to distance reduction
          - Distance penalty (-0.05*dist): continuous pull toward goal
          - Survival bonus (+0.05): discourages early episode termination
          - Altitude penalty: penalizes flying too high or too low
        """
        dist = float(np.linalg.norm(self._pos - self._goal))

        # Arrival bonus — early return to avoid double-counting
        if dist < GOAL_R:
            self._prev_dist = dist
            return 50.0

        # Progress shaping: clipped to [-1, +1] to prevent reward explosion
        if self._prev_dist is not None:
            r = float(np.clip((self._prev_dist - dist) * 10.0, -1.0, 1.0))
        else:
            r = 0.0
        self._prev_dist = dist

        r += -0.05 * dist   # Distance-based pull toward goal
        z = self._pos[2]
        if z > Z_MAX_OK:   r -= 1.0 * (z - Z_MAX_OK)   # Too high
        elif z < Z_MIN_OK: r -= 1.0 * (Z_MIN_OK - z)   # Too low
        r += 0.05           # Survival bonus

        return float(r)

    # ── Termination ───────────────────────────────────────────────────────────
    def _done(self):
        """
        Episode termination conditions:
          success      : reached goal (dist < GOAL_R)
          crash        : hit the floor (z < CRASH_Z)
          ceiling_hit  : flew too high (z > CEIL_Z)
          out_of_range : exceeded safe boundary ±8m
          timeout      : exceeded MAX_STEPS
        """
        p, dist = self._pos, float(np.linalg.norm(self._pos - self._goal))

        if dist < GOAL_R:
            print(f"[ENV] SUCCESS steps={self._step}")
            return True, {"result": "success",      "steps": self._step}
        if p[2] < CRASH_Z:
            return True, {"result": "crash",         "steps": self._step}
        if p[2] > CEIL_Z:
            return True, {"result": "ceiling_hit",   "steps": self._step}
        if abs(p[0]) > SAFE_RANGE or abs(p[1]) > SAFE_RANGE:
            print(f"[ENV] out_of_range ({p[0]:+.1f},{p[1]:+.1f})")
            return True, {"result": "out_of_range",  "steps": self._step}
        if self._step >= MAX_STEPS:
            return True, {"result": "timeout",       "steps": self._step}
        return False, {}
