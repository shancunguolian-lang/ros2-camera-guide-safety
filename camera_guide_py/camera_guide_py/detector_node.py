import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class CameraGuideDetector(Node):
    def __init__(self) -> None:
        super().__init__("camera_guide_detector")

        self.declare_parameter("source_mode", "camera")
        self.declare_parameter("camera_index", 0)
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("min_area", 1500.0)
        self.declare_parameter("show_window", False)

        self.source_mode = str(self.get_parameter("source_mode").value)
        self.camera_index = int(self.get_parameter("camera_index").value)
        rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self.min_area = float(self.get_parameter("min_area").value)
        self.show_window = bool(self.get_parameter("show_window").value)

        self.publisher_ = self.create_publisher(String, "/guide_cmd", 10)
        self.cap = None
        self.camera_ok = False
        self.step_count = 0

        if self.source_mode == "camera":
            self._open_camera()
        elif self.source_mode != "synthetic":
            self.get_logger().warn(
                f"Unknown source_mode '{self.source_mode}'. Fallback to STOP."
            )

        period = 1.0 / max(rate_hz, 1.0)
        self.timer = self.create_timer(period, self._control_loop)

        self.get_logger().info(
            f"Started detector_node (source_mode={self.source_mode}, "
            f"camera_index={self.camera_index}, rate={rate_hz}Hz, show_window={self.show_window})"
        )

    def _open_camera(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.camera_index)
        self.camera_ok = self.cap is not None and self.cap.isOpened()
        if not self.camera_ok:
            self.get_logger().warn(
                f"Camera index {self.camera_index} unavailable. Fallback to STOP."
            )

    def _publish_cmd(self, cmd: str) -> None:
        msg = String()
        msg.data = cmd
        self.publisher_.publish(msg)

    def _make_synthetic_frame(self) -> np.ndarray:
        w, h = 640, 480
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)

        phase = self.step_count % 80
        self.step_count += 1

        if phase < 20:
            cx = int(w * 0.18)
            cv2.circle(frame, (cx, h // 2), 45, (0, 0, 255), -1)
        elif phase < 40:
            cx = int(w * 0.50)
            cv2.circle(frame, (cx, h // 2), 45, (0, 0, 255), -1)
        elif phase < 60:
            cx = int(w * 0.82)
            cv2.circle(frame, (cx, h // 2), 45, (0, 0, 255), -1)

        return frame

    def _detect_command(self, frame: np.ndarray) -> tuple[str, np.ndarray]:
        vis = frame.copy()
        _, w, _ = frame.shape

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 110, 80])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 110, 80])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return "STOP", vis

        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < self.min_area:
            return "STOP", vis

        x, y, bw, bh = cv2.boundingRect(largest)
        cx = x + bw / 2.0
        norm_x = cx / float(w)

        if norm_x < 0.35:
            cmd = "LEFT"
        elif norm_x > 0.65:
            cmd = "RIGHT"
        else:
            cmd = "FORWARD"

        if self.show_window:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
            cv2.circle(vis, (int(cx), int(y + bh / 2.0)), 6, (0, 0, 255), -1)
            cv2.putText(
                vis,
                f"CMD: {cmd} (area={int(area)})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

        return cmd, vis

    def _control_loop(self) -> None:
        if self.source_mode == "synthetic":
            frame = self._make_synthetic_frame()
        elif self.source_mode == "camera":
            if not self.camera_ok or self.cap is None:
                self._publish_cmd("STOP")
                return
            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.get_logger().warn(
                    "Failed to read frame from camera. Publishing STOP."
                )
                self._publish_cmd("STOP")
                self.camera_ok = False
                self._open_camera()
                return
        else:
            self._publish_cmd("STOP")
            return

        cmd, vis = self._detect_command(frame)
        self._publish_cmd(cmd)

        if self.show_window:
            cv2.imshow("Camera Guide View", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self.get_logger().info("Quit key pressed. Publishing STOP.")
                self._publish_cmd("STOP")
                rclpy.shutdown()

    def destroy_node(self) -> None:
        self._publish_cmd("STOP")
        if self.cap is not None:
            self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraGuideDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
