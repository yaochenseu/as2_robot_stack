#!/usr/bin/env python3
"""容器内：订阅 /cmd_vel 和 /estop，通过 UDP 发给宿主机上的 SportClient 桥。"""
import json
import os
import socket
import struct
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, Float32

UDP_ADDR = ('127.0.0.1', 9998)
DEFAULT_LEASE_PATH = '/tmp/as2_motion_lease.json'
SPORT_PACK = struct.Struct('<fff?3x')


def read_active_lease_owner(lease_path=None, now=None):
    """Read active motion lease owner (read-only); returns None if idle/missing/expired/corrupt."""
    path = lease_path or os.environ.get('AS2_MOTION_LEASE_PATH', DEFAULT_LEASE_PATH)
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        owner = str(data.get('owner', '') or '').strip()
        exp = float(data.get('expires_at', 0.0))
    except Exception:
        return None
    t = time.time() if now is None else float(now)
    if owner and owner != 'IDLE' and exp > t:
        return owner
    return None


def should_yield_to_other_lease(estop, lease_path=None, now=None):
    """Return True if cmd_vel_udp must silently yield UDP 9998 (never blocks estop=True)."""
    if bool(estop):
        return False
    owner = read_active_lease_owner(lease_path=lease_path, now=now)
    return bool(owner is not None and owner != 'NAV')


class Sender(Node):
    def __init__(self):
        super().__init__('cmd_vel_udp')
        self.vx = self.vy = self.wz = 0.0
        self.estop = False
        self.speed_limit = 0.5
        self.align_enabled = False
        self.align_cmd = (0.0, 0.0, 0.0)
        self.align_t = 0.0
        self.last = self.get_clock().now()
        self.lease_path = os.environ.get('AS2_MOTION_LEASE_PATH', DEFAULT_LEASE_PATH)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, qos_profile_sensor_data)
        self.create_subscription(Bool, '/estop', self.on_estop, 10)
        self.create_subscription(Float32, '/speed_limit', self.on_speed, 10)
        self.create_subscription(Bool, '/align_enable', self.on_align_enable, 10)
        self.create_subscription(Twist, '/align_cmd_vel', self.on_align_cmd, 10)
        self.create_timer(0.05, self.tick)
        self.get_logger().info('cmd_vel_udp ready -> 127.0.0.1:9998')

    def on_cmd(self, m):
        self.vx, self.vy, self.wz = m.linear.x, m.linear.y, m.angular.z
        self.last = self.get_clock().now()

    def on_estop(self, m):
        self.estop = bool(m.data)

    def on_speed(self, m):
        self.speed_limit = max(0.1, min(1.0, m.data))

    def on_align_enable(self, m):
        self.align_enabled = bool(m.data)

    def on_align_cmd(self, m):
        self.align_cmd = (m.linear.x, m.linear.y, m.angular.z)
        self.align_t = self.get_clock().now().nanoseconds / 1e9

    def tick(self):
        if self.estop:
            self.sock.sendto(SPORT_PACK.pack(0.0, 0.0, 0.0, True), UDP_ADDR)
            return
        if should_yield_to_other_lease(self.estop, lease_path=self.lease_path):
            return
        now = self.get_clock().now().nanoseconds / 1e9
        stale = (self.get_clock().now() - self.last).nanoseconds / 1e9 > 0.5
        if self.align_enabled:
            fresh = (now - self.align_t) < 0.3
            ax, ay, az = self.align_cmd if fresh else (0.0, 0.0, 0.0)
            L = self.speed_limit
            ax = max(-L, min(L, ax)); ay = max(-L, min(L, ay)); az = max(-L, min(L, az))
            self.sock.sendto(SPORT_PACK.pack(ax, ay, az, False), UDP_ADDR)
            return
        vx = 0.0 if stale else self.vx
        vy = 0.0 if stale else self.vy
        wz = 0.0 if stale else self.wz
        L = self.speed_limit
        vx = max(-L, min(L, vx)); vy = max(-L, min(L, vy)); wz = max(-L, min(L, wz))
        self.sock.sendto(SPORT_PACK.pack(vx, vy, wz, False), UDP_ADDR)


def main():
    rclpy.init(); rclpy.spin(Sender()); rclpy.shutdown()


if __name__ == '__main__':
    main()
