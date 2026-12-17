#!/usr/bin/env python3
import os
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
import torch
import torch.nn as nn


class TargetClassifierCNN(nn.Module):
    """Google Colab で学習したモデルと同一構造の CNN"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class PIDController:
    def __init__(self, kp: float, ki: float, kd: float, out_limit: float, i_limit: float = 100.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.out_limit = out_limit
        self.i_limit = i_limit
        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

    def reset(self):
        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

    def compute(self, error: float, now_sec: float) -> float:
        if self.prev_time is None:
            dt = 0.03
        else:
            dt = max(now_sec - self.prev_time, 1e-3)

        self.integral += error * dt
        self.integral = max(-self.i_limit, min(self.i_limit, self.integral))

        if self.prev_error is None:
            derivative = 0.0
        else:
            derivative = (error - self.prev_error) / dt

        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        output = max(-self.out_limit, min(self.out_limit, output))

        self.prev_error = error
        self.prev_time = now_sec
        return output


class VisualServoNode(Node):
    def __init__(self):
        super().__init__('visual_servo_node')
        self.bridge = CvBridge()
        self.sub = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/servo_cmd', 10)

        self.target_w = 70.0
        self.pos_tol_px = 30.0
        self.size_tol_px = 15.0
        self.grasp_hold_sec = 0.3

        self.state = 'SEARCH'
        self.in_tol_start_time = None

        self.pid_x = PIDController(kp=0.004, ki=0.0002, kd=0.0005, out_limit=0.4)
        self.pid_y = PIDController(kp=0.003, ki=0.0002, kd=0.0005, out_limit=0.4)
        self.pid_z = PIDController(kp=0.008, ki=0.0005, kd=0.0010, out_limit=0.5)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dl_model = TargetClassifierCNN().to(self.device)
        model_path = os.path.expanduser('~/ros2_ws/src/vision_servo/models/target_classifier.pth')
        self.use_dl_model = False

        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.dl_model.load_state_dict(state_dict)
            self.dl_model.eval()
            self.use_dl_model = True
            self.get_logger().info(f'Loaded DL model from {model_path} on {self.device}')
        else:
            self.get_logger().warn(f'DL model not found at {model_path}; fallback to HSV only')

        self.get_logger().info('VisualServoNode (Step 3 + DL) started.')

    def detect_target(self, bgr_img: np.ndarray):
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        lower1 = np.array([0, 120, 70])
        upper1 = np.array([10, 255, 255])
        lower2 = np.array([170, 120, 70])
        upper2 = np.array([180, 255, 255])

        mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, 0.0, 0.0, 0.0

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 100.0:
            return False, 0.0, 0.0, 0.0

        x, y, w, h = cv2.boundingRect(largest)
        cx = x + w / 2.0
        cy = y + h / 2.0

        if self.use_dl_model:
            crop = bgr_img[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]
            if crop.size == 0:
                return False, 0.0, 0.0, 0.0
            resized = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            tensor = torch.from_numpy(np.transpose(resized, (2, 0, 1))).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logit = self.dl_model(tensor)
                prob = torch.sigmoid(logit).item()
            if prob < 0.5:
                return False, 0.0, 0.0, 0.0

        return True, float(cx), float(cy), float(w)

    def _reset_pids(self):
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()

    def image_callback(self, msg: Image):
        now_sec = time.monotonic()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h_img, w_img, _ = frame.shape
        center_x = w_img / 2.0
        center_y = h_img / 2.0

        detected, cx, cy, w = self.detect_target(frame)
        cmd = Twist()

        if not detected:
            self.state = 'SEARCH'
            self.in_tol_start_time = None
            self._reset_pids()
            self.cmd_pub.publish(cmd)
            self.get_logger().info('state=SEARCH | target not detected')
            return

        err_x = center_x - cx
        err_y = center_y - cy
        err_size = self.target_w - w

        within_tol = (
            abs(err_x) <= self.pos_tol_px
            and abs(err_y) <= self.pos_tol_px
            and abs(err_size) <= self.size_tol_px
        )

        if self.state == 'SEARCH':
            self.state = 'APPROACH'
            self.in_tol_start_time = None
            self._reset_pids()

        if self.state == 'APPROACH':
            if within_tol:
                if self.in_tol_start_time is None:
                    self.in_tol_start_time = now_sec
                elif (now_sec - self.in_tol_start_time) >= self.grasp_hold_sec:
                    self.state = 'GRASP'
                    self._reset_pids()
            else:
                self.in_tol_start_time = None

        if self.state == 'APPROACH':
            cmd.linear.y = self.pid_x.compute(err_x, now_sec)
            cmd.linear.z = -self.pid_y.compute(err_y, now_sec)
            cmd.linear.x = self.pid_z.compute(err_size, now_sec)
            cmd.angular.z = cmd.linear.y
            self.cmd_pub.publish(cmd)
            self.get_logger().info(
                f'state=APPROACH | err=({err_x:.1f}, {err_y:.1f}, {err_size:.1f}) '
                f'| cmd=({cmd.linear.x:.3f}, {cmd.linear.y:.3f}, {cmd.linear.z:.3f})'
            )
        elif self.state == 'GRASP':
            cmd.linear.x = 0.0
            cmd.linear.y = 0.0
            cmd.linear.z = 0.0
            cmd.angular.z = 0.0
            self.cmd_pub.publish(cmd)
            self.get_logger().info(
                f'state=GRASP | target locked & grasped | err=({err_x:.1f}, {err_y:.1f}, {err_size:.1f})'
            )


def main(args=None):
    rclpy.init(args=args)
    node = VisualServoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
