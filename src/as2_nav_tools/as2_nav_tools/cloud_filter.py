#!/usr/bin/env python3
"""点云预过滤：去近距噪声/地面以下，只保留定位所需的 base 高度带点，供 G2 全局搜索用。"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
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


class CloudFilter(Node):
    def __init__(self):
        super().__init__('as2_cloud_filter')
        self.input_topic = self.declare_parameter('input_topic', '/utlidar/cloud_livox_mid360').value
        self.output_topic = self.declare_parameter('output_topic', '/filtered_cloud').value
        self.min_range = float(self.declare_parameter('min_range', 0.8).value)
        self.z_min = float(self.declare_parameter('z_min', 0.0).value)
        self.z_max = float(self.declare_parameter('z_max', 2.0).value)
        self.voxel = float(self.declare_parameter('voxel', 0.10).value)
        self.base_frame = self.declare_parameter('base_frame', 'base_link').value

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(PointCloud2, self.output_topic, 5)
        self.create_subscription(PointCloud2, self.input_topic, self.on_cloud, qos_profile_sensor_data)
        self.get_logger().info(
            'cloud_filter: %s -> %s (range>=%.2f, z=[%.2f,%.2f], voxel=%.2f)'
            % (self.input_topic, self.output_topic, self.min_range, self.z_min, self.z_max, self.voxel))
        self.n_in = 0
        self.n_out = 0

    def on_cloud(self, msg):
        self.n_in += 1
        if self.n_in in (1, 10) or self.n_in % 20 == 0:
            self.get_logger().info('cloud_filter: in=%d out=%d' % (self.n_in, self.n_out))
        if msg.width * msg.height == 0:
            return
        frame = msg.header.frame_id or 'hesai_lidar'
        tf = None
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, frame, msg.header.stamp)
        except Exception:
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, frame, rclpy.time.Time())
            except Exception:
                return
        names = {f.name: f for f in msg.fields}
        if not all(k in names for k in ('x', 'y', 'z')):
            return
        n, step = msg.width * msg.height, msg.point_step
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        arr = np.lib.stride_tricks.as_strided(raw, shape=(n, step), strides=(step, 1))

        def get(name):
            off = names[name].offset
            return arr[:, off:off+4].copy().view('<f4').ravel()

        x, y, z = get('x'), get('y'), get('z')
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        x, y, z = x[ok], y[ok], z[ok]
        rng = np.sqrt(x*x + y*y + z*z)
        q = tf.transform.rotation
        t = tf.transform.translation
        R = quat_to_matrix(q.x, q.y, q.z, q.w)
        pb = np.stack([x, y, z], 1) @ R.T + np.array([t.x, t.y, t.z])
        mask = (rng >= self.min_range) & (pb[:, 2] >= self.z_min) & (pb[:, 2] <= self.z_max)
        if not mask.any():
            return
        x, y, z = x[mask], y[mask], z[mask]
        vox = max(self.voxel, 1e-3)
        key = ((np.floor(x/vox).astype(np.int64) << 40)
               ^ (np.floor(y/vox).astype(np.int64) << 20)
               ^ (np.floor(z/vox).astype(np.int64) & 0xfffff))
        _, idx = np.unique(key, return_index=True)
        pts = np.stack([x[idx], y[idx], z[idx]], 1).astype('<f4')

        out = PointCloud2()
        out.header = msg.header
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
        self.n_out += 1


def main():
    rclpy.init()
    rclpy.spin(CloudFilter())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
