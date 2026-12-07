#include <chrono>
#include <string>

#include "geometry_msgs/msg/twist.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

using namespace std::chrono_literals;

class TurtleSafetyNode : public rclcpp::Node {
public:
  TurtleSafetyNode() : Node("turtle_safety_node"), current_cmd_("STOP") {
    sub_ = this->create_subscription<std_msgs::msg::String>(
        "/guide_cmd", 10,
        [this](const std_msgs::msg::String::SharedPtr msg) {
          current_cmd_ = msg->data;
          last_msg_time_ = this->now();
        });

    pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/turtle1/cmd_vel", 10);
    last_msg_time_ = this->now();

    // 0.1秒（10Hz）ごとに制御指令を配信
    timer_ = this->create_wall_timer(100ms, std::bind(&TurtleSafetyNode::controlLoop, this));
  }

private:
  void controlLoop() {
    geometry_msgs::msg::Twist twist;

    // 0.5秒以上 /guide_cmd が届かない場合は安全停止（タイムアウト監視）
    const double elapsed = (this->now() - last_msg_time_).seconds();
    if (elapsed > 0.5) {
      twist.linear.x = 0.0;
      twist.angular.z = 0.0;
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "Timeout: no /guide_cmd received. Safety STOP.");
    } else if (current_cmd_ == "FORWARD") {
      twist.linear.x = 1.5;
      twist.angular.z = 0.0;
    } else if (current_cmd_ == "LEFT") {
      twist.linear.x = 0.5;
      twist.angular.z = 1.2;
    } else if (current_cmd_ == "RIGHT") {
      twist.linear.x = 0.5;
      twist.angular.z = -1.2;
    } else {
      // "STOP" や想定外の文字列はすべて安全停止
      twist.linear.x = 0.0;
      twist.angular.z = 0.0;
    }

    pub_->publish(twist);
  }

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Time last_msg_time_;
  std::string current_cmd_;
};

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TurtleSafetyNode>());
  rclcpp::shutdown();
  return 0;
}
