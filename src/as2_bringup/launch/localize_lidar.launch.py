"""新定位链路：lidar_localization_ros2（3D NDT）+ G2 全局重定位 + 兼容桥。

与旧栈接口保持一致：
  /pcl_pose -> /body_pose、/lio/odom
  原始点云 + TF -> /lio/cloud_world
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

NAV_DATA = '/home/unitree/ros2_ws/as2_nav/data'


def generate_launch_description():
    share = get_package_share_directory('as2_bringup')
    params_file = os.path.join(share, 'params', 'as2_localization.yaml')
    default_map = os.path.join(NAV_DATA, 'maps', 'as2_map_sor_full.pcd')

    map_path = LaunchConfiguration('map_path')
    occupancy_yaml = LaunchConfiguration('occupancy_yaml')
    cloud_topic = LaunchConfiguration('cloud_topic')
    imu_topic = LaunchConfiguration('imu_topic')
    global_search_engine = LaunchConfiguration('global_search_engine')

    return LaunchDescription([
        DeclareLaunchArgument('map_path', default_value=default_map,
                              description='3D 点云地图（PCD/PLY）'),
        DeclareLaunchArgument('occupancy_yaml',
                              default_value=os.path.join(NAV_DATA, 'maps', 'occupancy', 'as2_occ.yaml'),
                              description='2D occupancy（G2 需要，bbs3d 也要求作 fallback）'),
        DeclareLaunchArgument('cloud_topic', default_value='/utlidar/cloud_livox_mid360'),
        DeclareLaunchArgument('imu_topic', default_value='/utlidar/imu_livox_mid360'),
        DeclareLaunchArgument('global_search_engine', default_value='bbs3d',
                              description='bbs3d（3D 搜索，支持多层）或 bbs2d'),

        # base_link -> hesai_lidar（实测外参）
        Node(
            name='base_to_lidar_tf',
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['--x', '0.283', '--y', '0.0', '--z', '0.078',
                       '--qx', '0.508508', '--qy', '0.555133',
                       '--qz', '0.444604', '--qw', '0.485360',
                       '--frame-id', 'base_link', '--child-frame-id', 'hesai_lidar'],
        ),

        # 定位主节点
        Node(
            name='lidar_localization',
            package='lidar_localization_ros2',
            executable='lidar_localization_node',
            parameters=[params_file, {'map_path': map_path}],
            remappings=[('/cloud', cloud_topic), ('/imu', imu_topic)],
            output='screen',
        ),

        # 生命周期激活
        Node(
            name='lidar_localization_startup',
            package='lidar_localization_ros2',
            executable='start_lifecycle_node.py',
            arguments=['lidar_localization'],
            output='screen',
        ),

        # G2：全图重定位服务
        Node(
            name='global_localization_node',
            package='lidar_localization_ros2',
            executable='global_localization_node.py',
            parameters=[{
                'occupancy_yaml': occupancy_yaml,
                'map_path': map_path,
                'global_search_engine': global_search_engine,
                'cloud_topic': '/filtered_cloud',
                'global_frame_id': 'world',
                'base_frame_id': 'base_link',
                'max_candidates': 16,
                'sparse_band_min_points': 512,
                'bbs3d_min_level_res_m': 0.2,
                'bbs3d_scan_leaf_m': 0.2,
                'bbs3d_top_k': 16,
                'bbs3d_min_separation_m': 1.5,
                'enable_registration_scoring': True,
                'registration_refine_candidates': True,
                'registration_score_gate': 6.0,
                'ndt_resolution': 0.5,
                'ndt_scan_voxel_leaf_size': 0.2,
                'ndt_target_voxel_leaf_size': 0.2,
                'ndt_local_map_radius': 0.0,
                'ndt_max_iterations': 40,
                'ndt_num_threads': 2,
                'bbs3d_num_threads': 4,
            }],
            output='screen',
        ),

    ])
