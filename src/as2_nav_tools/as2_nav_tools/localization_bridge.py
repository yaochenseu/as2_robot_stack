#!/usr/bin/env python3
"""兼容桥：lidar_localization 输出 -> 旧导航栈接口。

/pcl_pose (PoseWithCovarianceStamped, world 系) -> /lio/odom + /body_pose (Odometry)
原始点云 + TF -> /lio/cloud_world (world 系，保留原始字段)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2

import tf2_ros


def quat_to_matrix(x, y, z, w):
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return np.array([
        [1-2*(yy+zz), 2*(xy-wz), 2*(xz+wy)],
        [2*(xy+wz), 1-2*(xx+zz), 2*(yz-wx)],
        [2*(xz-wy), 2*(yz+wx), 1-2*(xx+yy)],
    ])


class LocalizationBridge(Node):
    def __init__(self):
        super().__init__('as2_localization_bridge')
        self.world_frame = self.declare_parameter('world_frame', 'world').value
        self.base_frame = self.declare_parameter('base_frame', 'base_link').value
        pose_topic = self.declare_parameter('pose_topic', '/pcl_pose').value
        odom_topic = self.declare_parameter('odom_topic', '/lio/odom').value
        body_topic = self.declare_parameter('body_topic', '/body_pose').value
        cloud_in = self.declare_parameter('cloud_in_topic', '/filtered_cloud').value
        cloud_out = self.declare_parameter('cloud_out_topic', '/lio/cloud_world').value

        self.pub_odom = self.create_publisher(Odometry, odom_topic, 10)
        self.pub_body = self.create_publisher(Odometry, body_topic, 10)
        self.voxel = float(self.declare_parameter('voxel', 0.10).value)
        self.pub_world = self.create_publisher(PointCloud2, cloud_out, 5)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        pose_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PoseWithCovarianceStamped, pose_topic, self.on_pose,
                                 pose_qos)
        self.create_subscription(PointCloud2, cloud_in, self.on_cloud,
                                 qos_profile_sensor_data)
        self.n_pose = 0
        self.n_in = 0
        self.n_out = 0
        self.get_logger().info(
            'localization_bridge ready: %s -> %s/%s; %s -> %s'
            % (pose_topic, odom_topic, body_topic, cloud_in, cloud_out))

    def on_pose(self, msg):
        od = Odometry()
        od.header.stamp = msg.header.stamp
        od.header.frame_id = self.world_frame
        od.child_frame_id = self.base_frame
        od.pose = msg.pose
        self.pub_odom.publish(od)
        self.pub_body.publish(od)
        self.n_pose += 1
        if self.n_pose == 1 or self.n_pose % 200 == 0:
            self.get_logger().info('pose bridge: count=%d' % self.n_pose)

    def on_cloud(self, msg):
        self.n_in += 1
        if msg.width * msg.height == 0:
            return
        frame = msg.header.frame_id or 'hesai_lidar'
        tf = None
        for when in (msg.header.stamp, rclpy.time.Time()):
            try:
                tf = self.tf_buffer.lookup_transform(self.world_frame, frame, when)
                break
            except Exception:
                continue
        if tf is None:
            return
        names = {f.name: f for f in msg.fields}
        if not all(k in names for k in ('x', 'y', 'z')):
            return
        n, step = msg.width * msg.height, msg.point_step
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        arr = np.lib.stride_tricks.as_strided(raw, shape=(n, step), strides=(step, 1))
        xyz = np.zeros((n, 3), dtype=np.float64)
        for i, name in enumerate(('x', 'y', 'z')):
            off = names[name].offset
            xyz[:, i] = arr[:, off:off+4].copy().view('<f4').ravel()
        ok = np.isfinite(xyz).all(axis=1)
        xyz = xyz[ok]
        if xyz.size == 0:
            return
        q = tf.transform.rotation
        t = tf.transform.translation
        R = quat_to_matrix(q.x, q.y, q.z, q.w)
        world = xyz @ R.T + np.array([t.x, t.y, t.z])
        vox = max(self.voxel, 1e-3)
        key = ((np.floor(world[:, 0]/vox).astype(np.int64) << 40)
               ^ (np.floor(world[:, 1]/vox).astype(np.int64) << 20)
               ^ (np.floor(world[:, 2]/vox).astype(np.int64) & 0xfffff))
        _, idx = np.unique(key, return_index=True)
        pts = world[idx].astype('<f4')
        out = PointCloud2()
        out.header = msg.header
        out.header.frame_id = self.world_frame
        out.height = 1
        out.width = len(pts)
        from sensor_msgs.msg import PointField
        out.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                      PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                      PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)]
        out.point_step = 12
        out.row_step = 12 * len(pts)
        out.is_bigendian = False
        out.is_dense = True
        out.data = pts.tobytes()
        self.pub_world.publish(out)
        self.n_out += 1
        if self.n_out in (1, 20) or self.n_out % 200 == 0:
            self.get_logger().info('cloud world: in=%d out=%d' % (self.n_in, self.n_out))


def main():
    rclpy.init()
    rclpy.spin(LocalizationBridge())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
