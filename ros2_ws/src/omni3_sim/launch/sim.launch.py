"""Chạy omni3 trong Gazebo.

    ros2 launch omni3_sim sim.launch.py                  # cửa sổ Gazebo
    ros2 launch omni3_sim sim.launch.py headless:=true   # không cửa sổ
    ros2 launch omni3_sim sim.launch.py rviz:=true       # thêm RViz
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler,
                            SetEnvironmentVariable, Shutdown)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    pkg = get_package_share_directory('omni3_sim')
    description_share = os.path.dirname(get_package_share_directory('omni3_description'))
    robot_description = xacro.process_file(
        os.path.join(pkg, 'urdf', 'omni3_sim.urdf.xacro')).toxml()

    # Gazebo tìm package://omni3_description/... trong GZ_SIM_RESOURCE_PATH.
    resource_path = SetEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH',
        os.pathsep.join(filter(None, [description_share, os.environ.get('GZ_SIM_RESOURCE_PATH')])))

    # Trên máy nhiều card mạng (Wi-Fi, Docker, VPN), khoảng 1/8 lần khởi động các tiến trình Gazebo
    # không tìm thấy nhau và /clock, /scan im lặng mãi. Chỉ dùng loopback thì không bị.
    loopback = SetEnvironmentVariable('GZ_IP', os.environ.get('GZ_IP') or '127.0.0.1')

    # Gọi thẳng `gz sim` thay vì gz_sim.launch.py của ros_gz_sim: bản đó bọc trong shell nên
    # tín hiệu tắt không tới Gazebo, để lại server chạy mồ côi.
    def gz_sim(*flags, condition):
        return ExecuteProcess(
            cmd=['gz', 'sim', '-r', *flags, os.path.join(pkg, 'worlds', 'room.sdf')],
            name='gazebo', output='screen', on_exit=Shutdown(), condition=condition)

    headless = LaunchConfiguration('headless')
    gazebo = [gz_sim('-s', '--headless-rendering', condition=IfCondition(headless)),
              gz_sim(condition=UnlessCondition(headless))]

    state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher', output='screen',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}])

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', output='screen',
        parameters=[{'config_file': os.path.join(pkg, 'config', 'bridge.yaml'),
                     'use_sim_time': True}])

    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-topic', 'robot_description', '-name', 'omni3'])

    joint_states = Node(
        package='controller_manager', executable='spawner', output='screen',
        arguments=['joint_state_broadcaster'])

    wheels = Node(
        package='controller_manager', executable='spawner', output='screen',
        arguments=['wheel_velocity_controller'])

    # Bộ điều khiển giữ lệnh cuối mãi, chỉ cổng này biết dừng xe khi hết lệnh. Nó chết thì tắt hết.
    gateway = Node(
        package='omni3_sim', executable='wheel_gateway.py', output='screen',
        parameters=[{'use_sim_time': True}], on_exit=Shutdown())

    rviz = Node(
        package='rviz2', executable='rviz2', output='screen',
        arguments=['-d', os.path.join(pkg, 'config', 'omni3.rviz')],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')))

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false', choices=['true', 'false'],
                              description='Chạy Gazebo không cửa sổ'),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false'],
                              description='Mở RViz'),
        resource_path, loopback, *gazebo, state_publisher, bridge, spawn, gateway, rviz,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[joint_states])),
        RegisterEventHandler(OnProcessExit(target_action=joint_states, on_exit=[wheels])),
    ])
