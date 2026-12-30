"""Tọa độ xe chỉ từ lidar, vừa chạy vừa vẽ bản đồ. Cần có /scan và TF của xe (robot_state_publisher).

    ros2 launch omni3_rl localization.launch.py use_sim_time:=true    # Gazebo
    ros2 launch omni3_rl localization.launch.py                       # xe thật

Gốc bản đồ là chỗ xe đứng lúc bật. Ra TF map -> odom -> base_footprint và /omni3/pose_ban_do.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = Path(__file__).resolve().parents[1]


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')

    # Theo dõi chính lidar (base_frame_id = lidar_link), lidar_pose.py lo phần đổi ra tâm xe.
    lidar_odometry = Node(
        package='rf2o_laser_odometry', executable='rf2o_laser_odometry_node', output='screen',
        parameters=[{'laser_scan_topic': '/scan', 'odom_topic': '/lidar_odom',
                     'base_frame_id': 'lidar_link', 'odom_frame_id': 'lidar_start',
                     'publish_tf': False, 'init_pose_from_topic': '', 'freq': 30.0,
                     'use_sim_time': use_sim_time}],
        # Bản này in cảnh báo mỗi vòng lặp chưa có vòng quét mới.
        ros_arguments=['--log-level', 'error'])

    lidar_pose = Node(package='omni3_rl', executable='lidar_pose.py', output='screen',
                      parameters=[{'use_sim_time': use_sim_time}])

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(
            get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py'))),
        launch_arguments={'slam_params_file': str(PKG / 'config' / 'slam.yaml'),
                          'use_sim_time': use_sim_time}.items())

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false', choices=['true', 'false'],
                              description='true khi chạy với Gazebo'),
        lidar_odometry, lidar_pose, slam])
