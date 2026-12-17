#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "cv_bridge/cv_bridge.hpp"
#include <opencv2/opencv.hpp>

using namespace std::chrono_literals;

class CameraPublisherNode : public rclcpp::Node
{
public:
  CameraPublisherNode()
  : Node("camera_publisher_node"), step_(0)
  {
    publisher_ = this->create_publisher<sensor_msgs::msg::Image>("image_raw", 10);

    timer_ = this->create_wall_timer(
      30ms, std::bind(&CameraPublisherNode::timer_callback, this));

    RCLCPP_INFO(this->get_logger(), "CameraPublisherNode (simulated target) started.");
  }

private:
  void timer_callback()
  {
    int width = 640;
    int height = 480;
    cv::Mat frame(height, width, CV_8UC3, cv::Scalar(30, 30, 30));

    // 画面中央の十字線を表示（視覚サーボの目標基準）
    cv::line(frame, cv::Point(width / 2, 0), cv::Point(width / 2, height), cv::Scalar(80, 80, 80), 1);
    cv::line(frame, cv::Point(0, height / 2), cv::Point(width, height / 2), cv::Scalar(80, 80, 80), 1);

    // 対象物（赤い矩形）の位置とサイズを周期変化させる
    double t = step_ * 0.05;
    int cx = width / 2 + static_cast<int>(150.0 * std::sin(t));
    int cy = height / 2 + static_cast<int>(60.0 * std::cos(t * 0.7));
    int box_size = 60 + static_cast<int>(25.0 * std::sin(t * 0.5));

    cv::Point pt1(cx - box_size / 2, cy - box_size / 2);
    cv::Point pt2(cx + box_size / 2, cy + box_size / 2);
    cv::rectangle(frame, pt1, pt2, cv::Scalar(0, 0, 255), -1);

    step_++;

    std_msgs::msg::Header header;
    header.stamp = this->get_clock()->now();
    header.frame_id = "camera_link";

    auto img_msg = cv_bridge::CvImage(header, "bgr8", frame).toImageMsg();
    publisher_->publish(*img_msg);
  }

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr publisher_;
  rclcpp::TimerBase::SharedPtr timer_;
  int step_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<CameraPublisherNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
