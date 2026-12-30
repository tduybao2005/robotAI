"""Xe tự đi tới B trong Gazebo: Gazebo + tọa độ từ lidar + mạng nơ ron + RViz.

    ros2 launch omni3_rl go_to_goal.launch.py                      # bấm 2D Goal Pose trong RViz
    ros2 launch omni3_rl go_to_goal.launch.py headless:=true rviz:=false
    ros2 launch omni3_rl go_to_goal.launch.py model:=<file .npz>    # mạng khác
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, Shutdown
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = Path(__file__).resolve().parents[1]


def include(path, **arguments):
    # GroupAction giữ tham số ở trong: không thì rviz:=false của Gazebo tắt luôn RViz ở dưới.
    return GroupAction([IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)), launch_arguments=arguments.items())])


def generate_launch_description():
    simulation = include(
        Path(get_package_share_directory('omni3_sim'), 'launch', 'sim.launch.py'),
        headless=LaunchConfiguration('headless'), rviz='false')
    localization = include(PKG / 'launch' / 'localization.launch.py', use_sim_time='true')

    go_to_goal = Node(
        package='omni3_rl', executable='go_to_goal.py', output='screen',
        parameters=[{'model': LaunchConfiguration('model'), 'use_sim_time': True}],
        on_exit=Shutdown())

    rviz = Node(
        package='rviz2', executable='rviz2', output='screen',
        arguments=['-d', str(PKG / 'config' / 'nav.rviz')], parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')))

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false', choices=['true', 'false'],
                              description='Chạy Gazebo không cửa sổ'),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false'],
                              description='Mở RViz để bấm B'),
        DeclareLaunchArgument('model', default_value=str(PKG / 'models' / 'champion.npz'),
                              description='File .npz của mạng'),
        simulation, localization, go_to_goal, rviz])
