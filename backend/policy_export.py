"""Export a trained navigation policy as a standalone ROS 2 Python package.

The exported package:
  - Embeds the policy weights as base64 inside the Python node (no separate files needed).
  - Requires only: rclpy, geometry_msgs, sensor_msgs, numpy, stable-baselines3 (CPU).
  - Subscribes to /scan (LaserScan) and /odom (Odometry).
  - Publishes /cmd_vel (Twist) at 20 Hz.
  - Accepts a /goal_pose (PoseStamped) topic to change the navigation target at runtime.
  - Has an emergency-stop subscriber on /estop (Bool): any True message stops the robot.
  - Works completely offline — does not connect to RoboForge at runtime.
"""
from __future__ import annotations

import base64
import io
import os
import zipfile
from typing import Any, Optional

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "navigation")
NAV_MODEL_PATH = os.path.join(MODEL_DIR, "nav_policy.zip")


def _policy_b64() -> Optional[str]:
    """Read the latest trained navigation policy and base64-encode it."""
    if not os.path.exists(NAV_MODEL_PATH):
        return None
    with open(NAV_MODEL_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _policy_node_src(policy_b64: str, target: list, max_range: float = 8.0) -> str:
    tx, ty = float(target[0]), float(target[1])
    return f'''#!/usr/bin/env python3
"""RoboForge standalone navigation policy node.
Auto-generated — do not edit by hand. Re-export from RoboForge to update.

Subscribes:
  /scan          sensor_msgs/LaserScan   -- LiDAR readings
  /odom          nav_msgs/Odometry       -- robot pose and velocity
  /goal_pose     geometry_msgs/PoseStamped  -- optional: change goal at runtime
  /estop         std_msgs/Bool           -- True = emergency stop

Publishes:
  /cmd_vel       geometry_msgs/Twist     -- navigation commands at 20 Hz
"""
import base64, io, math, threading, time
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

POLICY_B64 = """{policy_b64}"""
TARGET = [{tx}, {ty}]
MAX_RANGE = {max_range}
MAX_LINEAR = 0.5     # m/s
MAX_ANGULAR = 1.5    # rad/s
BEAMS = 8
BEAM_ANGLES_DEG = [-180, -135, -90, -45, 0, 45, 90, 135]


def _load_policy():
    import tempfile, zipfile as zf
    data = base64.b64decode(POLICY_B64)
    tmp = tempfile.mktemp(suffix=".zip")
    with open(tmp, "wb") as f:
        f.write(data)
    from stable_baselines3 import PPO
    policy = PPO.load(tmp, device="cpu")
    import os; os.unlink(tmp)
    return policy


def _build_obs(rx, ry, yaw, vlin, vang, tx, ty, beams):
    dx = tx - rx; dy = ty - ry
    local_x =  dx * math.cos(-yaw) - dy * math.sin(-yaw)
    local_y =  dx * math.sin(-yaw) + dy * math.cos(-yaw)
    dist = math.hypot(dx, dy)
    heading_err = math.atan2(dy - 0, dx - 0)
    heading_err = math.atan2(math.sin(heading_err - yaw), math.cos(heading_err - yaw))
    obs = [
        np.clip(local_x / 10.0, -1.0, 1.0),
        np.clip(local_y / 10.0, -1.0, 1.0),
        np.clip(dist / 15.0, 0.0, 1.0),
        np.clip(heading_err / math.pi, -1.0, 1.0),
        np.clip(vlin / MAX_LINEAR, -1.0, 1.0),
        np.clip(vang / MAX_ANGULAR, -1.0, 1.0),
    ]
    obs += [min(b, MAX_RANGE) / MAX_RANGE for b in beams]
    obs += [np.clip(rx / 5.0, -2.0, 2.0), np.clip(ry / 5.0, -2.0, 2.0)]
    return np.array(obs, dtype=np.float32)


class NavPolicyNode(Node):
    def __init__(self):
        super().__init__("roboforge_nav_policy")
        self.get_logger().info("Loading RoboForge navigation policy...")
        self.policy = _load_policy()
        self.get_logger().info("Policy loaded. Navigating to %s", TARGET)
        self.target = list(TARGET)
        self.rx = self.ry = self.yaw = self.vlin = self.vang = 0.0
        self.beams = [MAX_RANGE] * BEAMS
        self.stopped = False
        self._lock = threading.Lock()
        self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.create_subscription(Odometry, "/odom", self._odom_cb, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self._goal_cb, 10)
        self.create_subscription(Bool, "/estop", self._estop_cb, 10)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_timer(0.05, self._control_cb)   # 20 Hz

    def _scan_cb(self, msg):
        ranges = np.array(msg.ranges, dtype=float)
        ranges = np.where(np.isfinite(ranges), ranges, MAX_RANGE)
        n = len(ranges)
        beams = []
        for ang_deg in BEAM_ANGLES_DEG:
            ang_rad = math.radians(ang_deg)
            idx = int(round((ang_rad - msg.angle_min) / msg.angle_increment)) % n
            beams.append(float(np.clip(ranges[idx], msg.range_min or 0.0, MAX_RANGE)))
        with self._lock:
            self.beams = beams

    def _odom_cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        with self._lock:
            self.rx, self.ry, self.yaw = p.x, p.y, yaw
            self.vlin = msg.twist.twist.linear.x
            self.vang = msg.twist.twist.angular.z

    def _goal_cb(self, msg):
        with self._lock:
            self.target = [msg.pose.position.x, msg.pose.position.y]
        self.get_logger().info("New goal: %s", self.target)

    def _estop_cb(self, msg):
        if msg.data:
            self.stopped = True
            self.get_logger().warn("EMERGENCY STOP received.")

    def _control_cb(self):
        twist = Twist()
        if self.stopped:
            self.pub.publish(twist)
            return
        with self._lock:
            obs = _build_obs(self.rx, self.ry, self.yaw, self.vlin, self.vang,
                             self.target[0], self.target[1], self.beams)
        action, _ = self.policy.predict(obs, deterministic=True)
        dist = math.hypot(self.target[0] - self.rx, self.target[1] - self.ry)
        if dist < 0.25:
            self.get_logger().info("Goal reached (%.2f m).", dist)
            self.pub.publish(twist)
            return
        twist.linear.x = float(np.clip(action[0] * MAX_LINEAR, -MAX_LINEAR, MAX_LINEAR))
        twist.angular.z = float(np.clip(action[1] * MAX_ANGULAR, -MAX_ANGULAR, MAX_ANGULAR))
        self.pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = NavPolicyNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
'''


def _launch_src(target: list) -> str:
    return f'''from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(package="roboforge_nav_policy", executable="nav_policy_node",
             name="roboforge_nav_policy",
             parameters=[{{"target_x": {float(target[0])}, "target_y": {float(target[1])}}}],
             output="screen"),
    ])
'''


def _readme(target: list, floor: str, eval_result: Optional[dict]) -> str:
    s = f"""# RoboForge Navigation Policy

Trained for factory navigation on **{floor}** floor.
Goal: ({target[0]:.2f}, {target[1]:.2f}) m from the robot's starting position.

"""
    if eval_result:
        t = eval_result.get("trained", {})
        u = eval_result.get("untrained", {})
        s += f"""## Measured performance (simulation, held-out test set)

| Metric | Untrained | Trained |
|---|---|---|
| Success rate | {u.get('success_rate', 0):.0%} | {t.get('success_rate', 0):.0%} |
| Collision rate | {u.get('collision_rate', 0):.0%} | {t.get('collision_rate', 0):.0%} |
| Mean time to goal | — | {t.get('mean_time_s', 0):.1f} s |

Domain randomisation applied during training: friction profiles ({floor}), payload 0–5 kg, motor
lag 2 steps (~100 ms), LiDAR noise, dropout, minimum-range cutoff and angular-offset jitter,
obstacle position shift ±0.5 m, gravity slope ±3%.

**These numbers are from simulation. Test on your hardware before production deployment.**

"""
    s += """## Setup

```bash
# 1. Install
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
unzip roboforge_nav_policy.zip
cd ~/ros2_ws
pip install stable-baselines3[extra]  # CPU-only: pip install stable-baselines3
colcon build --packages-select roboforge_nav_policy
source install/setup.bash

# 2. Run
ros2 launch roboforge_nav_policy navigate.launch.py

# 3. Send a new goal at runtime
ros2 topic pub /goal_pose geometry_msgs/PoseStamped \\
  '{header: {frame_id: map}, pose: {position: {x: 5.0, y: 2.0, z: 0.0}}}'

# 4. Emergency stop
ros2 topic pub /estop std_msgs/Bool '{data: true}'
```

## Topics

| Topic | Type | Direction |
|---|---|---|
| /scan | sensor_msgs/LaserScan | Subscribe |
| /odom | nav_msgs/Odometry | Subscribe |
| /goal_pose | geometry_msgs/PoseStamped | Subscribe |
| /estop | std_msgs/Bool | Subscribe |
| /cmd_vel | geometry_msgs/Twist | Publish (20 Hz) |

## Sim-to-real notes

The policy was trained with randomised friction, sensor noise and motor lag.
If it fails on your hardware, record a ROS 2 bag and re-upload to RoboForge
to auto-calibrate the simulation and retrain.
"""
    return s


def build_zip(target: list, floor: str = "concrete",
              eval_result: Optional[dict] = None) -> bytes:
    """Build the standalone ROS 2 package zip. Returns bytes."""
    b64 = _policy_b64()
    if b64 is None:
        raise FileNotFoundError("No trained navigation policy found. Train one first (Nav > Train).")
    buf = io.BytesIO()
    pkg = "roboforge_nav_policy"
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{pkg}/package.xml",
                    f'<?xml version="1.0"?><package format="3"><name>{pkg}</name>'
                    f'<version>1.0.0</version><description>RoboForge standalone nav policy</description>'
                    f'<maintainer email="dev@roboforge.ai">RoboForge</maintainer>'
                    f'<license>Apache-2.0</license><depend>rclpy</depend>'
                    f'<depend>geometry_msgs</depend><depend>nav_msgs</depend>'
                    f'<depend>sensor_msgs</depend><depend>std_msgs</depend>'
                    f'<export><build_type>ament_python</build_type></export></package>')
        zf.writestr(f"{pkg}/setup.py",
                    f'from setuptools import setup\nfrom glob import glob\nimport os\n'
                    f'setup(name="{pkg}", version="1.0.0",\n'
                    f'  packages=["{pkg}"],\n'
                    f'  data_files=[("share/ament_index/resource_index/packages",["resource/{pkg}"]),\n'
                    f'    ("share/{pkg}",["package.xml"]),\n'
                    f'    (os.path.join("share","{pkg}","launch"),glob("launch/*.launch.py"))],\n'
                    f'  install_requires=["setuptools","stable-baselines3"],zip_safe=True,\n'
                    f'  entry_points={{"console_scripts":["nav_policy_node={pkg}.nav_policy_node:main"]}})')
        zf.writestr(f"{pkg}/setup.cfg",
                    f"[develop]\nscript_dir=$base/lib/{pkg}\n[install]\ninstall_scripts=$base/lib/{pkg}\n")
        zf.writestr(f"{pkg}/resource/{pkg}", "")
        zf.writestr(f"{pkg}/{pkg}/__init__.py", "")
        zf.writestr(f"{pkg}/{pkg}/nav_policy_node.py",
                    _policy_node_src(b64, target, max_range=8.0))
        zf.writestr(f"{pkg}/launch/navigate.launch.py", _launch_src(target))
        zf.writestr(f"{pkg}/README.md", _readme(target, floor, eval_result))
    return buf.getvalue()
