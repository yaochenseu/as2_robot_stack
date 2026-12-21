#!/usr/bin/env python3
"""把 PCT 的 /pct_path 转成 SCAN 的 /initial_path（transient_local）。"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import Path

class Relay(Node):
    def __init__(self):
        super().__init__('pct_path_relay')
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(Path, '/initial_path', latched)
        self.sub = self.create_subscription(Path, '/pct_path', self.cb, 10)
        self.get_logger().info('pct_path_relay: /pct_path -> /initial_path')

    def cb(self, msg):
        self.pub.publish(msg)
        self.get_logger().info(f'relayed path with {len(msg.poses)} poses')

def main():
    rclpy.init(); rclpy.spin(Relay()); rclpy.shutdown()

if __name__ == '__main__':
    main()
