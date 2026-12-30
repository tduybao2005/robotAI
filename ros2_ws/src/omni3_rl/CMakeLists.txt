cmake_minimum_required(VERSION 3.22)
project(omni3_rl NONE)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})
install(DIRECTORY config launch models DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/train.py scripts/watch.py scripts/lidar_pose.py scripts/go_to_goal.py
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)
  ament_add_pytest_test(test_world test/test_world.py)
  ament_add_pytest_test(test_sim test/test_sim.py)
  ament_add_pytest_test(test_policy test/test_policy.py)
  ament_add_pytest_test(test_evaluate test/test_evaluate.py)
  ament_add_pytest_test(test_ga test/test_ga.py)
  ament_add_pytest_test(test_symmetry test/test_symmetry.py)
  ament_add_pytest_test(test_train test/test_train.py TIMEOUT 360)
  ament_add_pytest_test(test_lidar_pose test/test_lidar_pose.py)
  ament_add_pytest_test(test_navigator test/test_navigator.py)
  add_launch_test(test/test_parity.launch.py TIMEOUT 240)
  add_launch_test(test/test_localization.launch.py TIMEOUT 360)
  add_launch_test(test/test_go_to_goal.launch.py TIMEOUT 480)
endif()

ament_package()
