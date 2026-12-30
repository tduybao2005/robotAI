#!/usr/bin/env python3
"""Tọa độ xe trong bản đồ, chỉ tính từ lidar -> /omni3/pose_ban_do [x, y, θ].

rf2o tính lidar đã đi bao nhiêu giữa hai vòng quét. Node này đổi ra chuyển động của tâm xe (TF odom ->
base_footprint) cho slam_toolbox, rồi ghép với TF map -> odom mà slam_toolbox trả về.

Không để rf2o tự đổi ra tâm xe: nó chỉ hỏi vị trí lidar trên xe đúng một lần lúc bật, chưa có TF thì
coi như lidar ở giữa xe mãi mãi (đo được 5/16 lần bật), nên xe xoay là tọa độ sai.

Mỗi vòng quét mới phát đúng một lần; mất /scan thì im, để người nhận biết tọa độ đã cũ.
"""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

MAP_TOO_OLD = 1.0                 # s, slam_toolbox im lâu hơn mức này thì tọa độ không còn tin được


def compose(a, b):
    """Dời b (viết trong hệ a) nối tiếp sau a; mỗi thứ là (x, y, góc)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def car_from_lidar(lidar, mount):
    """Tâm xe đã dời bao nhiêu, từ quãng dời của lidar và chỗ gắn lidar trên xe."""
    x, y, yaw = mount
    c, s = math.cos(yaw), math.sin(yaw)
    return compose(compose(mount, lidar), (-c * x - s * y, s * x - c * y, -yaw))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def flat(transform):
    t = transform.transform.translation
    return t.x, t.y, yaw_of(transform.transform.rotation)


class LidarPose(Node):

    def __init__(self):
        super().__init__('lidar_pose')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.mount = None
        self.publisher = self.create_publisher(Float64MultiArray, '/omni3/pose_ban_do', 10)
        self.create_subscription(Odometry, '/lidar_odom', self.on_lidar, 10)

    def on_lidar(self, msg):
        try:
            if self.mount is None:
                self.mount = flat(self.buffer.lookup_transform(
                    'base_footprint', msg.child_frame_id, Time()))
        except TransformException as error:
            self.wait_for(f'vị trí lidar trên xe: {error}')
            return
        p = msg.pose.pose
        car = car_from_lidar((p.position.x, p.position.y, yaw_of(p.orientation)), self.mount)

        t = TransformStamped()
        t.header.stamp, t.header.frame_id = msg.header.stamp, 'odom'
        t.child_frame_id = 'base_footprint'
        t.transform.translation.x, t.transform.translation.y = car[:2]
        t.transform.rotation.z = math.sin(car[2] / 2)
        t.transform.rotation.w = math.cos(car[2] / 2)
        self.broadcaster.sendTransform(t)

        try:
            correction = self.buffer.lookup_transform('map', 'odom', Time())
        except TransformException as error:
            self.wait_for(f'slam_toolbox: {error}')
            return
        age = Time.from_msg(msg.header.stamp) - Time.from_msg(correction.header.stamp)
        if age.nanoseconds * 1e-9 > MAP_TOO_OLD:
            self.wait_for('slam_toolbox: TF map -> odom đã ngừng')
            return
        x, y, yaw = compose(flat(correction), car)
        self.publisher.publish(Float64MultiArray(
            data=[x, y, math.atan2(math.sin(yaw), math.cos(yaw))]))

    def wait_for(self, what):
        self.get_logger().info(f'Chưa có tọa độ, đang chờ {what}', throttle_duration_sec=5.0)


def main():
    rclpy.init()
    try:
        rclpy.spin(LidarPose())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
