cmake_minimum_required(VERSION 3.22)
project(omni3_description NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config meshes urdf DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_meshes test/test_meshes.py)
  ament_add_pytest_test(test_urdf test/test_urdf.py)
endif()

ament_package()
