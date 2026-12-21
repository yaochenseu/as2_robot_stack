#!/usr/bin/env python3
"""PCT / G2 切层守护节点（as2_pct_floor_reloader）。

在不修改第三方 PCT-SCAN-ROS2 / lidar_localization_ros2 源码的前提下，监听 /elevator_fsm/floor_switch：
1. 按目标楼层 tomogram.pickle 重启 pct_planner/planner_node；
2. 可选（manage_g2=True）按目标楼层 map_pcd + occupancy_yaml 重启 global_localization_node.py（G2）。
"""
import json
import os
import subprocess
import time
from typing import List

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class PctFloorReloader(Node):
    def __init__(self):
        super().__init__("as2_pct_floor_reloader")
        self.pct_root = str(
            self.declare_parameter("pct_root", "/home/unitree/ros2_ws/src/PCT-SCAN-ROS2").value
        )
        self.pct_bin = str(
            self.declare_parameter(
                "pct_bin",
                "/home/unitree/ros2_ws/src/PCT-SCAN-ROS2/install/pct_planner/lib/pct_planner/planner_node",
            ).value
        )
        self.start_topic = str(
            self.declare_parameter("start_topic", "/pct_start_pose").value
        )
        self.frame_id = str(self.declare_parameter("frame_id", "world").value)
        self.log_path = str(
            self.declare_parameter("log_path", "/home/unitree/ros2_ws/as2_nav/data/logs/pct.log").value
        )
        self.current_tomogram = str(self.declare_parameter("initial_tomogram", "").value)

        self.manage_g2 = bool(self.declare_parameter("manage_g2", False).value)
        self.g2_script = str(
            self.declare_parameter(
                "g2_script",
                "/home/unitree/ros2_ws/install/lidar_localization_ros2/lib/lidar_localization_ros2/global_localization_node.py",
            ).value
        )
        self.g2_cloud_topic = str(
            self.declare_parameter("g2_cloud_topic", "/filtered_cloud").value
        )
        self.g2_log_path = str(
            self.declare_parameter("g2_log_path", "/home/unitree/ros2_ws/as2_nav/data/logs/g2.log").value
        )
        self.current_map_pcd = str(self.declare_parameter("initial_map_pcd", "").value)
        self.current_occ_yaml = str(self.declare_parameter("initial_occupancy_yaml", "").value)

        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(String, "/elevator_fsm/floor_switch", self.on_floor_switch, latched)
        self.get_logger().info(
            "as2_pct_floor_reloader ready (initial_tomogram=%s, manage_g2=%s)"
            % (self.current_tomogram, self.manage_g2)
        )

    @staticmethod
    def _is_alive(pattern: str) -> bool:
        return (
            subprocess.run(
                ["pgrep", "-f", pattern],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )

    @staticmethod
    def _restart_process(
        kill_pattern: str,
        cmd: List[str],
        log_path: str,
        banner: str,
        term_wait_sec: float = 0.8,
    ) -> None:
        subprocess.run(["pkill", "-TERM", "-f", kill_pattern], check=False)
        time.sleep(term_wait_sec)
        subprocess.run(["pkill", "-KILL", "-f", kill_pattern], check=False)
        time.sleep(0.2)

        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(log_path, "ab") as logf:
            logf.write(banner.encode("utf-8"))
            logf.flush()
            subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)

    def _reload_pct(self, floor_id: str, tomo: str) -> None:
        if not tomo:
            self.get_logger().warn("floor_switch (%s) has empty tomogram path" % floor_id)
            return
        if not os.path.isfile(tomo):
            self.get_logger().warn("tomogram file not found: %s (keeping existing pct)" % tomo)
            return
        pattern = "pct_planner/planner[_]node"
        if tomo == self.current_tomogram:
            if self._is_alive(pattern):
                self.get_logger().info("tomogram unchanged (%s) and planner_node alive; skip restart" % tomo)
                return
            self.get_logger().warn("tomogram unchanged (%s) but planner_node not alive; restarting" % tomo)

        if not self.pct_bin or not os.path.isfile(self.pct_bin):
            self.get_logger().error("pct_bin missing (%s); refusing to kill existing planner_node" % self.pct_bin)
            return

        self.get_logger().info("reloading pct_planner -> floor=%s tomogram=%s" % (floor_id, tomo))
        cmd = [
            self.pct_bin,
            "--ros-args",
            "-p", "rsg_root:=%s" % self.pct_root,
            "-p", "tomogram_path:=%s" % tomo,
            "-p", "frame_id:=%s" % self.frame_id,
            "-p", "publish_tomogram:=False",
            "-p", "optimize_path:=False",
            "-p", "start_topic:=%s" % self.start_topic,
            "-p", "enable_interactive_markers:=False",
        ]
        banner = "\n=== [pct_floor_reloader %s] floor=%s tomogram=%s ===\n" % (
            time.strftime("%F %T"), floor_id, tomo
        )
        self._restart_process(pattern, cmd, self.log_path, banner, term_wait_sec=0.8)
        self.current_tomogram = tomo
        self.get_logger().info("pct_planner restarted with %s" % tomo)

    def _reload_g2(self, floor_id: str, map_pcd: str, occ_yaml: str) -> None:
        if not self.manage_g2:
            return
        if not map_pcd or not occ_yaml:
            self.get_logger().warn(
                "floor_switch (%s) missing map_pcd or occupancy_yaml (keeping existing G2)" % floor_id
            )
            return
        if not os.path.isfile(map_pcd) or not os.path.isfile(occ_yaml):
            self.get_logger().warn(
                "G2 asset missing for %s (map=%s, occ=%s); keeping existing G2"
                % (floor_id, map_pcd, occ_yaml)
            )
            return
        if not self.g2_script or not os.path.isfile(self.g2_script):
            self.get_logger().error("g2_script missing (%s); refusing to kill existing G2" % self.g2_script)
            return

        pattern = "global_localization[_]node"
        if (map_pcd, occ_yaml) == (self.current_map_pcd, self.current_occ_yaml):
            if self._is_alive(pattern):
                self.get_logger().info("G2 map unchanged (%s) and alive; skip restart" % map_pcd)
                return
            self.get_logger().warn("G2 map unchanged (%s) but not alive; restarting" % map_pcd)

        self.get_logger().info("reloading G2 -> floor=%s map=%s occ=%s" % (floor_id, map_pcd, occ_yaml))
        cmd = [
            "python3",
            self.g2_script,
            "--ros-args",
            "-p", "occupancy_yaml:=%s" % occ_yaml,
            "-p", "map_path:=%s" % map_pcd,
            "-p", "global_search_engine:=bbs3d",
            "-p", "cloud_topic:=%s" % self.g2_cloud_topic,
            "-p", "global_frame_id:=%s" % self.frame_id,
            "-p", "base_frame_id:=base_link",
            "-p", "max_candidates:=16",
            "-p", "sparse_band_min_points:=512",
            "-p", "bbs3d_min_level_res_m:=0.25",
            "-p", "bbs3d_scan_leaf_m:=0.4",
            "-p", "bbs3d_top_k:=5",
            "-p", "bbs3d_min_separation_m:=2.0",
            "-p", "bbs3d_timeout_sec:=5.0",
            "-p", "enable_registration_scoring:=True",
            "-p", "registration_refine_candidates:=True",
            "-p", "registration_score_gate:=6.0",
            "-p", "ndt_resolution:=0.5",
            "-p", "ndt_scan_voxel_leaf_size:=0.2",
            "-p", "ndt_target_voxel_leaf_size:=0.2",
            "-p", "ndt_local_map_radius:=0.0",
            "-p", "ndt_max_iterations:=40",
            "-p", "ndt_num_threads:=2",
            "-p", "bbs3d_num_threads:=4",
        ]
        banner = "\n=== [pct_floor_reloader G2 %s] floor=%s map=%s occ=%s ===\n" % (
            time.strftime("%F %T"), floor_id, map_pcd, occ_yaml
        )
        self._restart_process(pattern, cmd, self.g2_log_path, banner, term_wait_sec=0.6)
        self.current_map_pcd = map_pcd
        self.current_occ_yaml = occ_yaml
        self.get_logger().info("G2 restarted for %s (%s)" % (floor_id, map_pcd))

    def on_floor_switch(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except Exception as e:
            self.get_logger().warn("invalid floor_switch json: %s" % e)
            return

        floor_id = str(data.get("floor_id", ""))
        tomo = str(data.get("tomogram", "") or "").strip()
        map_pcd = str(data.get("map_pcd", "") or "").strip()
        occ_yaml = str(data.get("occupancy_yaml", "") or "").strip()

        self._reload_pct(floor_id, tomo)
        self._reload_g2(floor_id, map_pcd, occ_yaml)


def main():
    rclpy.init()
    node = PctFloorReloader()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
