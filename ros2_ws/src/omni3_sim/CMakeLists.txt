cmake_minimum_required(VERSION 3.22)
project(omni3_sim NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch urdf worlds DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/teleop scripts/wheel_gateway.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)
  ament_add_pytest_test(test_config test/test_config.py)
  ament_add_pytest_test(test_gateway test/test_gateway.py)
  add_launch_test(test/test_drive.launch.py TIMEOUT 240)
  add_launch_test(test/test_lidar.launch.py TIMEOUT 240)
endif()

ament_package()
