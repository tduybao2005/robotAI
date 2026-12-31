cmake_minimum_required(VERSION 3.22)
project(reinforcement_learning NONE)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/train.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_ga test/test_ga.py)
  ament_add_pytest_test(test_train test/test_train.py TIMEOUT 360)
endif()

ament_package()
