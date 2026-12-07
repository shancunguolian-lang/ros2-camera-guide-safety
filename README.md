# ROS2 Camera Guide & Safety Mini System

## Overview
- `camera_guide_py`: カメラ映像（またはフォールバック状態）から誘導・停止指令 (`/guide_cmd`) を配信するPythonノード
- `turtle_safety_cpp`: `/guide_cmd` を受信して `turtlesim` を制御し、`STOP` やタイムアウト（0.5s）で安全停止するC++ノード

## Build & Run
cd ~/ros2_ws
colcon build
source install/setup.bash
ros2 run turtlesim turtlesim_node
ros2 run turtle_safety_cpp safety_node
ros2 run camera_guide_py detector_node
