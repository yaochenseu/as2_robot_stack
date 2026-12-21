#!/usr/bin/env python3
"""A 模式：喂给 SCAN 前的世界点云清洗。

只删除机器人自身周围（水平半径 param robot_radius）的点，避免腿/机身点被 SCAN 当成障碍；
其余点原样转发（输出 xyz 三字段，SCAN 的 grid_map 只用到 xyz）。
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Odometry


class ScanCloudFilter(Node):
    def __init__(self):
        super().__init__('as2_scan_cloud_filter')
        self.robot_radius = float(self.declare_parameter('robot_radius', 0.55).value)
        self.in_topic = self.declare_parameter('input_topic', '/lio/cloud_world').value
        self.out_topic = self.declare_parameter('output_topic', '/lio/cloud_world_filtered').value
        self.pose_topic = self.declare_parameter('pose_topic', '/body_pose').value
        self.pub = self.create_publisher(PointCloud2, self.out_topic, 5)
        self.pose = None
        self.create_subscription(PointCloud2, self.in_topic, self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.pose_topic, self.on_pose, qos_profile_sensor_data)
        self.n_in = 0
        self.n_keep = 0
        self.get_logger().info('scan_cloud_filter: %s -> %s (剔除机器人周围 %.2f m)'
                               % (self.in_topic, self.out_topic, self.robot_radius))

    def on_pose(self, m):
        self.pose = m.pose.pose.position

    def on_cloud(self, m):
        if self.pose is None or m.width * m.height == 0:
            return
        names = {f.name: f for f in m.fields}
        if not all(k in names for k in ('x', 'y', 'z')):
            return
        n, step = m.width * m.height, m.point_step
        raw = np.frombuffer(m.data, dtype=np.uint8)
        arr = np.lib.stride_tricks.as_strided(raw, shape=(n, step), strides=(step, 1))

        def get(name):
            off = names[name].offset
            return arr[:, off:off+4].copy().view('<f4').ravel()

        x, y, z = get('x'), get('y'), get('z')
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        dx = x - self.pose.x
        dy = y - self.pose.y
        keep = ok & ((dx*dx + dy*dy) > self.robot_radius * self.robot_radius)
        if not keep.any():
            return
        pts = np.stack([x[keep], y[keep], z[keep]], 1).astype('<f4')
        out = PointCloud2()
        out.header = m.header
        out.height = 1
        out.width = len(pts)
        out.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                      PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                      PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)]
        out.point_step = 12
        out.row_step = 12 * len(pts)
        out.is_bigendian = False
        out.is_dense = True
        out.data = pts.tobytes()
        self.pub.publish(out)
        self.n_in += 1
        self.n_keep = len(pts)
        if self.n_in % 200 == 0:
            self.get_logger().info('scan_cloud_filter: in=%d keep=%d' % (self.n_in, self.n_keep))


def main():
    rclpy.init()
    rclpy.spin(ScanCloudFilter())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
