cmake_minimum_required(VERSION 3.16)
project(vmc_franka)

set(CMAKE_CXX_STANDARD 17)
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
set(DEPENDS controller_interface pluginlib rclcpp realtime_tools std_msgs)
foreach(package ${DEPENDS})
  find_package(${package} REQUIRED)
endforeach()

add_library(torque_relay SHARED src/torque_relay.cpp)
ament_target_dependencies(torque_relay ${DEPENDS})
pluginlib_export_plugin_description_file(controller_interface plugin.xml)

install(TARGETS torque_relay LIBRARY DESTINATION lib)
install(PROGRAMS scripts/vmc_node.py scripts/vmc_controller.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
ament_package()
