#!/usr/bin/env python3
"""体检：采样关键话题 6 秒，输出频率与当前位姿（在容器内运行）。"""
import time, math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2

rclpy.init()
n = Node('nav_bodycheck')
cnt = {'odom': 0, 'pose': 0, 'cloud': 0, 'cloud_f': 0}
pose = {'v': None}

def on_odom(m): cnt['odom'] += 1
def on_pose(m):
    cnt['pose'] += 1
    p = m.pose.pose.position; q = m.pose.pose.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    pose['v'] = (p.x, p.y, p.z, math.degrees(yaw))
def on_cloud(m): cnt['cloud'] += 1
def on_cloud_f(m): cnt['cloud_f'] += 1

n.create_subscription(Odometry, '/lio/odom', on_odom, qos_profile_sensor_data)
n.create_subscription(Odometry, '/body_pose', on_pose, qos_profile_sensor_data)
n.create_subscription(PointCloud2, '/lio/cloud_world', on_cloud, qos_profile_sensor_data)
n.create_subscription(PointCloud2, '/lio/cloud_world_filtered', on_cloud_f, qos_profile_sensor_data)

t = time.time()
while time.time() - t < 6:
    rclpy.spin_once(n, timeout_sec=0.05)
dt = time.time() - t
print('RATE odom=%.1f pose=%.1f cloud_world=%.1f cloud_filtered=%.1f' % (
    cnt['odom']/dt, cnt['pose']/dt, cnt['cloud']/dt, cnt['cloud_f']/dt))
if pose['v']:
    x, y, z, yaw = pose['v']
    print('POSE x=%.2f y=%.2f z=%.2f yaw=%.1f' % (x, y, z, yaw))
else:
    print('POSE none')
