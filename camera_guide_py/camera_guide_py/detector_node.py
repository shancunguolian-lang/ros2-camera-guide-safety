import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class CameraDetectorNode(Node):
    def __init__(self):
        super().__init__('camera_detector_node')
        self.publisher_ = self.create_publisher(String, '/guide_cmd', 10)

        # カメラID 0 を開く（WSL2等で開けない場合は cap.isOpened() が False になる）
        self.cap = cv2.VideoCapture(0)
        self.camera_ok = self.cap.isOpened()

        if not self.camera_ok:
            self.get_logger().warn(
                'カメラ(index 0)を開けません。安全のため STOP を配信し続けます。'
            )

        # 0.1秒（10Hz）ごとに処理を実行
        self.timer = self.create_timer(0.1, self.timer_callback)

    def publish_cmd(self, cmd_text: str):
        msg = String()
        msg.data = cmd_text
        self.publisher_.publish(msg)
        self.get_logger().info(f'Publish /guide_cmd: {cmd_text}')

    def timer_callback(self):
        # カメラが使えない場合は安全停止
        if not self.camera_ok:
            self.publish_cmd('STOP')
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.publish_cmd('STOP')
            return

        height, width, _ = frame.shape

        # 例：赤〜オレンジ系の色領域を検出（必要に応じてHSV範囲を調整可能）
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = mask1 | mask2

        # 輪郭から一番大きい領域を探す
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            # 対象が見つからないときは安全停止
            self.publish_cmd('STOP')
            return

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)

        # 小さすぎるノイズや、近づきすぎ（安全停止合図）の判定
        if area < 800:
            self.publish_cmd('STOP')
            return
        if area > (width * height * 0.35):
            # 対象が極端に大きい＝接近／停止合図とみなして停止
            self.publish_cmd('STOP')
            return

        # 対象の中心x座標を計算
        x, y, w, h = cv2.boundingRect(largest)
        center_x = x + w / 2.0

        # 画面を左・中央・右の3エリアに分けて誘導指令を出す
        if center_x < width * 0.35:
            self.publish_cmd('LEFT')
        elif center_x > width * 0.65:
            self.publish_cmd('RIGHT')
        else:
            self.publish_cmd('FORWARD')

    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
