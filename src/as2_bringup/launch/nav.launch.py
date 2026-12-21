"""导航阶段：PCT 全局规划 + SCAN 局部规划 + 控制器 + 限速转发 + HMI。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

DATA_DIR = '/home/unitree/ros2_ws/as2_nav/data'
PCT_ROOT = '/home/unitree/ros2_ws/src/PCT-SCAN-ROS2'


def generate_launch_description():
    share = get_package_share_directory('as2_bringup')

    tomogram = LaunchConfiguration('tomogram')
    declare_tomogram = DeclareLaunchArgument(
        'tomogram',
        default_value=os.path.join(DATA_DIR, 'maps', 'as2_tomogram.pickle'),
        description='PCT tomogram pickle 路径',
    )

    pct = Node(
        package='pct_planner',
        executable='planner_node',
        name='pct_planner',
        parameters=[{
            'rsg_root': PCT_ROOT,
            'tomogram_path': tomogram,
            'frame_id': 'world',
            'publish_tomogram': False,
            'optimize_path': False,
        }],
        output='screen',
    )

    path_relay = Node(
        package='as2_nav_tools',
        executable='as2_pct_path_relay',
        name='pct_path_relay',
        output='screen',
    )

    scan_cloud_filter = Node(
        package='as2_nav_tools',
        executable='as2_scan_cloud_filter',
        name='scan_cloud_filter',
        parameters=[{'input_topic': '/lio/cloud_world',
                     'output_topic': '/lio/cloud_world_filtered',
                     'pose_topic': '/body_pose',
                     'robot_radius': 0.55}],
        output='screen',
    )

    scan = Node(
        package='scan_planner',
        executable='scan_planner_node',
        name='scan_planner_node',
        parameters=[os.path.join(share, 'params', 'as2_scan.yaml')],
        remappings=[('cloud', '/lio/cloud_world_filtered'), ('sensor_pose', '/lio/odom')],
        respawn=True,
        respawn_delay=2.0,
        output='screen',
    )

    controller = Node(
        package='scan_planner',
        executable='closed_loop_controller',
        name='closed_loop_controller',
        parameters=[os.path.join(share, 'params', 'as2_controller.yaml')],
        respawn=True,
        respawn_delay=2.0,
        output='screen',
    )

    cmd_udp = Node(
        package='as2_nav_tools',
        executable='as2_cmd_vel_udp',
        name='cmd_vel_udp',
        output='screen',
    )

    hmi = Node(
        package='as2_hmi',
        executable='hmi_server',
        name='as2_hmi',
        parameters=[{
            'points_file': os.path.join(DATA_DIR, 'points.json'),
            'map_image': os.path.join(DATA_DIR, 'map.png'),
            'map_meta': os.path.join(DATA_DIR, 'map_meta.json'),
            'http_port': 8080,
        }],
        output='screen',
    )

    return LaunchDescription([
        declare_tomogram,
        pct, path_relay, scan_cloud_filter, scan, controller, cmd_udp, hmi,
    ])
