"""定位阶段：Super-LIO 重定位 + 位姿中继（/lio/odom -> /body_pose）。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(
        get_package_share_directory('as2_bringup'), 'params', 'as2_reloc.yaml')

    relocation = Node(
        package='super_lio',
        executable='relocation_node',
        name='relocation_node',
        parameters=[params],
        output='screen',
    )
    pose_relay = Node(
        package='as2_nav_tools',
        executable='as2_pose_relay',
        name='as2_pose_relay',
        output='screen',
    )

    return LaunchDescription([relocation, pose_relay])
