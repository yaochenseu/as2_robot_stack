"""MuJoCo 3D simulation & tuning harness for Unitree As2 mutual-visibility accompaniment."""

from .scene_builder import (
    AS2_MJCF_PATH,
    AS2_MESH_DIR,
    HESAI_POS_BODY,
    HESAI_QUAT_XYZW,
    hesai_rot_base_from_lidar,
    build_as2_outdoor_xml,
    set_as2_kinematic_pose,
    set_mocap_pose,
    Hesai128Raycaster,
)

__all__ = [
    "AS2_MJCF_PATH",
    "AS2_MESH_DIR",
    "HESAI_POS_BODY",
    "HESAI_QUAT_XYZW",
    "hesai_rot_base_from_lidar",
    "build_as2_outdoor_xml",
    "set_as2_kinematic_pose",
    "set_mocap_pose",
    "Hesai128Raycaster",
]
