#!/usr/bin/env python3
"""把 Super-LIO 的 imu 位姿转成 body_pose（base_link），供 SCAN 使用。"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
import numpy as np

# T_imu_base: base_link 在 imu 系下的位姿（由外参算出）
T_IB = np.array([0.0101, -0.1146, -0.2701])
Q_IB = np.array([0.508525, 0.555135, 0.444576, -0.485377])

def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw,
                     aw*bw - ax*bx - ay*by - az*bz])

def qrot(q, v):
    x, y, z, w = q
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return R @ v

class Relay(Node):
    def __init__(self):
        super().__init__('as2_pose_relay')
        self.pub = self.create_publisher(Odometry, '/body_pose', 10)
        self.sub = self.create_subscription(Odometry, '/lio/odom', self.cb, qos_profile_sensor_data)

    def cb(self, m):
        q_wi = np.array([m.pose.pose.orientation.x, m.pose.pose.orientation.y,
                         m.pose.pose.orientation.z, m.pose.pose.orientation.w])
        p_wi = np.array([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z])
        p_wb = p_wi + qrot(q_wi, T_IB)
        q_wb = qmul(q_wi, Q_IB)
        q_wb /= np.linalg.norm(q_wb)
        out = Odometry()
        out.header = m.header
        out.header.frame_id = 'world'
        out.child_frame_id = 'base_link'
        out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = p_wb
        out.pose.pose.orientation.x, out.pose.pose.orientation.y = q_wb[0], q_wb[1]
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = q_wb[2], q_wb[3]
        out.twist = m.twist
        self.pub.publish(out)

def main():
    rclpy.init()
    rclpy.spin(Relay())
    rclpy.shutdown()

if __name__ == '__main__':
    main()
