# AS2 机器狗定位/导航 — B 模式提示词（精简版）

## 任务
这台 Unitree AS2 机器狗上有一套已工作的导航栈（A 模式），现在要完成并验证**独立的 B 模式**：用 `lidar_localization_ros2`（3D NDT）+ G2 全局重定位替换定位层，实现「任意位置开机 → 自动重定位 → 稳定位姿 → 正常导航」。
B 模式必须独立于 A 模式（切换使用，一次只跑一个），**不能破坏 A 模式**。

## 机器人/环境
- Unitree AS2 四足，Hesai JT128 雷达（ROS 话题名沿用 `utlidar/...livox_mid360`），雷达内置 IMU。
- 机载 Jetson（aarch64，Ubuntu）。主机 IP `192.168.10.162`，HMI 网页 `http://192.168.10.162:8080`。
- 所有节点跑在容器 `as2_slam`（镜像 `as2_slam:humble`，**host 网络**，挂载 `/home/unitree/ros2_ws` 与 `/home/unitree/cyclonedds_ws`）。命令需：`echo 123 | sudo -S docker exec -u 1000 as2_slam bash -c "..."`。
- ROS2 Humble + `rmw_cyclonedds_cpp`，需 `CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml`（机器人数据走原生 DDS，配置不对收不到数据）。
- 传感器：`/utlidar/cloud_livox_mid360`（PointCloud2，~10 Hz，frame `hesai_lidar`，52k–80k 点/帧，**近距点极多、最远约 6.5 m**）；`/utlidar/imu_livox_mid360`（Imu，145–170 Hz）。
- **时间戳坑**：点云 header.stamp 是机器人开机秒数（如 23912.5），不是 Unix 时间；`/initialpose` 必须用点云 stamp，否则定位节点会把扫描全部丢弃。
- 底盘链路：控制器 `/cmd_vel` → `as2_cmd_vel_udp`（UDP 127.0.0.1:9998）→ 宿主机 `sport_raw_bridge`（原生 DDS `rt/api/sport/request`）→ 机器狗。桥日志 `as2_nav/data/logs/bridge.log`。
- 机器人状态：`LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib /home/unitree/ros2_ws/as2_nav/host_tools/bin/read_state`（mode=3 站立）。**运动测试由人执行**。

## 目录与关键代码
项目根：`/home/unitree/ros2_ws`（无 git；备份在 `as2_nav/backup/`）。

| 路径 | 内容 |
|---|---|
| `src/as2_bringup/launch/localize.launch.py` | **A 模式定位**：super_lio relocation_node + pose_relay |
| `src/as2_bringup/launch/nav.launch.py` | A/B 共用导航：PCT 全局规划、SCAN 局部规划、控制器、cmd_udp、HMI、点云清洗中继 |
| `src/as2_bringup/launch/localize_lidar.launch.py` | **B 模式定位**：static TF、lidar_localization_node、lifecycle、G2 |
| `src/as2_bringup/params/` | `as2_reloc.yaml`（A 定位）、`as2_localization.yaml`（B 定位）、`as2_scan.yaml`、`as2_controller.yaml` |
| `src/as2_nav_tools/as2_nav_tools/` | `pose_relay.py`、`pct_path_relay.py`、`cmd_vel_udp.py`、`localization_bridge.py`（B 用：/pcl_pose→/lio/odom,/body_pose；过滤点云→/lio/cloud_world）、`cloud_filter.py`、`scan_cloud_filter.py`（A 用：剔除机器人自身点） |
| `src/as2_hmi/as2_hmi/hmi_server.py` | HMI 后端（网页+WS）；含自动重定位、卡住重发目标、到点朝向对齐；`static/` 前端 |
| `src/lidar_localization_ros2/` | 第三方 v1.14.0（C++ 定位节点 + `scripts/` 下 G2 全局搜索、occupancy 生成，源码不要改） |
| `src/ndt_omp_ros2/` | 第三方 NDT 后端（Humble 分支） |
| `src/super_lio/` | A 模式定位（已改，勿动；改动见 `as2_nav/docs/super_lio_changes.md`） |
| `src/PCT-SCAN-ROS2/` | 第三方 PCT+SCAN 规划/控制器（勿改；运行时需其 `.deps` 的 GTSAM/OSQP 进 `LD_LIBRARY_PATH`） |
| `as2_nav/data/maps/` | `as2_map_sor_full.pcd`（3D 地图 24.4M 点）、`as2_tomogram.pickle`（PCT）、`occupancy/as2_occ.*`（G2 用 2D 图）、`map.png`+`map_meta.json`（HMI） |
| `as2_nav/scripts/` | `start_nav.sh`（A 模式，默认）、`start_nav_lidar.sh`（B 模式）、`stop_nav.sh`（都清） |
| `as2_nav/data/logs/` | 各节点运行日志 + 一批调试脚本 |

## A 模式（基线，已可用）
`~/start_nav.sh`：宿主机控制桥 → `ros2 launch as2_bringup localize.launch.py`（等 Super-LIO ICP，1–2 分钟）→ `nav.launch.py` → 等 `/body_pose`。
已知修复（勿回退）：点云发布 `pub_step: 1`（世界点云 ~8 Hz）；`scan_cloud_filter` 剔除机器人 0.55 m 内自身点；HMI 卡住重发目标看门狗；SCAN 膨胀半径 0.22。

## B 模式（要完成的）
`~/start_nav_lidar.sh` 已有：static TF → `lidar_localization_node`（NDT_OMP）→ lifecycle 激活 → G2 全局重定位 → `cloud_filter`（原始点云→`/filtered_cloud`）→ `localization_bridge`（`/pcl_pose`→`/lio/odom`+`/body_pose`；`/filtered_cloud`→`/lio/cloud_world`）→ 共用导航链 + HMI。

已单独验证可用：给正确 `/initialpose` 时定位跟踪稳定（fitness ~0.0007）；G2 用 bbs3d+细粒度 NDT 打分时 top-1 能命中真值；HMI 多查询一致性投票能自动重定位；桥输出正常。

## 已知阻塞点（重点）
1. **冷启动大点云订阅静默失效**：节点冷启动后收 20–40 帧就永久收不到数据（进程活着、无报错）；单独重启该节点即恢复。C++ 的 Super-LIO relocation 也会中招（日志停在 `Map init success`，无 `INIT start...`）。临时对策：启动后检查日志/话题，没数据就自动重启一次；根因未定位（怀疑 CycloneDDS 与机器人原生 DDS 的大消息订阅匹配问题）。
2. **G2 候选质量依赖配置**：必须 bbs3d + `enable_registration_scoring` + 细 NDT（res 0.5、voxel 0.2、局部地图半径 20）+ 输入 `/filtered_cloud`（去近距/高度带）；粗配置会出现大量 1.0 平局。单次 query 约 2–40 s，HMI 用了多查询投票，要接受耗时。
3. **B 模式会经历 SCAN“幽灵障碍”**：近距/自身点被 SCAN 当障碍 → 规划瞬间失败 → 机器人不动。A 模式已通过 `scan_cloud_filter` 解决；B 的桥发布的世界点云已过滤，但仍需实测确认。
4. **进程清理坑**：`pkill -f` 要用字符集写法（如 `as2_[b]ringup`），否则会杀掉执行命令的 shell，导致新旧节点并存、话题冲突。

## 目标/验收
一条命令启动 B 模式后，无人干预完成全局重定位（HMI 自动或点按钮），`/body_pose` 稳定输出（静止位姿抖动 <2 cm、fitness <0.01），设短距目标能正常走、到点停；与 A 模式切换互不影响。机器人实际运动由人确认。

## 工作方式
- 机器人运动测试由人操作；你可以读传感器、起停节点、调参、改 HMI/桥/脚本。
- 大改架构前先说明方案；改第三方包（lidar_localization_ros2、ndt_omp_ros2、PCT-SCAN-ROS2、super_lio）前先问。
- 日志统一写 `as2_nav/data/logs/`，验证时给命令+关键输出证据。
- 详细背景/历史调试记录见同目录 `PROMPT_FOR_AI_B_MODE.md`（长版）。
