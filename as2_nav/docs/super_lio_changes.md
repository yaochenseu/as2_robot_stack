# Super-LIO 修改说明

`super_lio` 为第三方源码（无 git），本项目改动仅两处文件，重构前已备份到
`as2_nav/backup/as2_nav_backup_2026-12-02.tar.gz`。

## 1. src/lio/super_lio_reloc.cpp

| 位置 | 改动 |
|---|---|
| `kf_init()` ICP 收敛后 | 设置 `state.timestamp = measures_.imu.back().secs` |
| 同上 | 调用 `kf_->SetLastObsTime(...)`、`kf_->SetObsTime(...)`，避免观测时间未初始化导致 KF 发散 |
| 同上 | ICP 完成后 `data_wrapper_->clear()`，丢弃初始化期间积压的 IMU/点云 |
| `kf_init()` 收敛判断 | `icp.getFitnessScore() > 1.5` 时判定失败并重试 |

## 2. src/lio/ESKF.cpp

| 位置 | 改动 |
|---|---|
| `RightJacobianSO3()` | 小角度改用泰勒展开，避免数值退化 |
| `Predict()` 首帧 | `last_imu_.secs <= 0` 时跳过该帧，避免半帧加速度导致重力未抵消 |

## 配置（本项目使用）

- 重定位：`as2_nav/src/as2_bringup/params/as2_reloc.yaml`
  - `save_map_dir: "../../as2_nav/data/maps"`（代码会拼到 super_lio 包目录后，故用相对路径）
  - `map_name: as2_map_sor_full.pcd`
  - `init_pose: [0,0,0,0,0,0]`，要求机器人在起点附近
- 建图：`src/super_lio/config/hesai_as2.yaml`
