from setuptools import setup

package_name = 'as2_nav_tools'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='unitree',
    maintainer_email='unitree@local',
    description='AS2 导航中继节点',
    license='MIT',
    entry_points={
        'console_scripts': [
            'as2_pose_relay = as2_nav_tools.pose_relay:main',
            'as2_pct_path_relay = as2_nav_tools.pct_path_relay:main',
            'as2_cmd_vel_udp = as2_nav_tools.cmd_vel_udp:main',
            'as2_localization_bridge = as2_nav_tools.localization_bridge:main',
            'as2_cloud_filter = as2_nav_tools.cloud_filter:main',
            'as2_scan_cloud_filter = as2_nav_tools.scan_cloud_filter:main',
            'as2_elevator_fsm = as2_nav_tools.elevator_fsm:main',
            'as2_pct_floor_reloader = as2_nav_tools.pct_floor_reloader:main',
        ],
    },
)
