# vision_servo

ROS 2 Jazzy 上で動作する疑似カメラ配信・ターゲット検出・PID 視覚サーボ・状態遷移・深層学習推論連携のサンプルパッケージである。

## システム構成

- **配信ノード（C++）**: `camera_publisher_node` が `/image_raw`（`sensor_msgs/msg/Image`）を配信する。
- **制御・推論ノード（Python）**: `visual_servo_node.py` が `/image_raw` を購読し、ターゲット検出、状態遷移（`SEARCH` → `APPROACH` → `GRASP`）、PID 制御による `/servo_cmd`（`geometry_msgs/msg/Twist`）配信を行う。
- **深層学習モデル（PyTorch / Google Colab）**: `models/target_classifier.pth`（`TargetClassifierCNN`）を読み込み、検出矩形のターゲット判定に利用する。

## ビルドと実行手順

```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select vision_servo
source ~/ros2_ws/install/setup.bash

# ターミナル1: 配信ノード
ros2 run vision_servo camera_publisher_node

# ターミナル2: 視覚サーボ・状態遷移ノード
ros2 run vision_servo visual_servo_node.py
