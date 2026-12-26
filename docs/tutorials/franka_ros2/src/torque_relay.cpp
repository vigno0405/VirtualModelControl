// Sends the torques of the topic ~/torques to the arm, inside the 1 kHz loop of ros2_control.
// They are limited in size and in rate. When no new ones arrive for `timeout`, the arm brakes.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <controller_interface/controller_interface.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <realtime_tools/realtime_buffer.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

namespace vmc_franka {

using Torques = std_msgs::msg::Float64MultiArray;
using Result = controller_interface::CallbackReturn;
using Interfaces = controller_interface::InterfaceConfiguration;

class TorqueRelay : public controller_interface::ControllerInterface {
 public:
  Result on_init() override {
    auto_declare<std::vector<std::string>>("joints", {});
    auto_declare<std::vector<double>>("limits", {});
    auto_declare<std::vector<double>>("braking", {});
    auto_declare<double>("rate", 900.0);
    auto_declare<double>("timeout", 0.02);
    return Result::SUCCESS;
  }

  Interfaces command_interface_configuration() const override { return each("effort"); }
  Interfaces state_interface_configuration() const override { return each("velocity"); }

  Result on_configure(const rclcpp_lifecycle::State&) override {
    joints_ = get_node()->get_parameter("joints").as_string_array();
    limits_ = get_node()->get_parameter("limits").as_double_array();
    braking_ = get_node()->get_parameter("braking").as_double_array();
    rate_ = get_node()->get_parameter("rate").as_double();
    timeout_ = get_node()->get_parameter("timeout").as_double();
    if (joints_.empty() || limits_.size() != joints_.size() || braking_.size() != joints_.size()) {
      RCLCPP_ERROR(get_node()->get_logger(), "one limit and one braking per joint, please");
      return Result::ERROR;
    }
    subscription_ = get_node()->create_subscription<Torques>(
        "~/torques", rclcpp::QoS(1), [this](const Torques::SharedPtr message) {
          const auto& tau = message->data;
          const bool finite =
              std::all_of(tau.begin(), tau.end(), [](double x) { return std::isfinite(x); });
          if (tau.size() == joints_.size() && finite) {
            latest_.writeFromNonRT(Command{tau, ++received_});
          }
        });
    return Result::SUCCESS;
  }

  Result on_activate(const rclcpp_lifecycle::State&) override {
    sent_.assign(joints_.size(), 0.0);
    used_ = latest_.readFromNonRT()->number;  // nothing from before the start counts
    age_ = timeout_;
    return Result::SUCCESS;
  }

  controller_interface::return_type update(const rclcpp::Time&,
                                           const rclcpp::Duration& period) override {
    const Command& command = *latest_.readFromRT();
    age_ = command.number == used_ ? age_ + period.seconds() : 0.0;
    used_ = command.number;
    const double step = rate_ * std::min(period.seconds(), 0.001);
    for (size_t i = 0; i < joints_.size(); ++i) {
      const double wanted =
          age_ < timeout_ ? command.torques[i] : -braking_[i] * state_interfaces_[i].get_value();
      const double goal = std::clamp(wanted, -limits_[i], limits_[i]);
      sent_[i] += std::clamp(goal - sent_[i], -step, step);
      command_interfaces_[i].set_value(sent_[i]);
    }
    return controller_interface::return_type::OK;
  }

 private:
  struct Command {
    std::vector<double> torques;
    unsigned long number = 0;
  };

  Interfaces each(const std::string& quantity) const {
    Interfaces names{controller_interface::interface_configuration_type::INDIVIDUAL, {}};
    for (const auto& joint : joints_) {
      names.names.push_back(joint + "/" + quantity);
    }
    return names;
  }

  std::vector<std::string> joints_;
  std::vector<double> limits_, braking_, sent_;
  double rate_ = 0.0, timeout_ = 0.0, age_ = 0.0;
  unsigned long received_ = 0, used_ = 0;
  realtime_tools::RealtimeBuffer<Command> latest_;
  rclcpp::Subscription<Torques>::SharedPtr subscription_;
};

}  // namespace vmc_franka

PLUGINLIB_EXPORT_CLASS(vmc_franka::TorqueRelay, controller_interface::ControllerInterface)
