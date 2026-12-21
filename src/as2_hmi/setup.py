from setuptools import setup
from glob import glob

package_name = 'as2_hmi'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/static', glob('as2_hmi/static/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='unitree',
    maintainer_email='unitree@local',
    description='AS2 浏览器上位机',
    license='MIT',
    entry_points={
        'console_scripts': [
            'hmi_server = as2_hmi.hmi_server:main',
        ],
    },
)
