# 给接手 AI 的完整提示词：修复 AS2 机器狗「B 模式」新定位栈

> 你是接手本项目的 AI 工程师。请先完整读完本文档，再动任何代码。
> 本文档 = 机器狗完整背景 + 代码地图 + B 模式现状 + 已定位的阻塞点 + 工作清单 + 验收标准 + 调试命令。
> 规则：**只修 B 模式，不许破坏 A 模式**（见 §3）；**机器人运动只能由人执行**（你只能发传感器/建图/定位相关命令，不能发运动指令）；**大改架构前必须先问人**。

---

## 0. 一句话任务

让「B 模式」= 基于 `lidar_localization_ros2`（3D NDT）+ G2 全局重定位的新定位栈，能够：

1. 一条命令启动，自动完成任意位置的全局重定位，输出稳定位姿；
2. 位姿/点云接口与旧导航栈（PCT + SCAN + 控制器 + HMI）兼容，机器人能正常导航；
3. 与「A 模式」（已验证可用的 Super-LIO 定位栈）**各自独立**，可切换，互不破坏。

A 模式当前是好的、正在使用；B 模式已有 90% 代码，卡在一个系统性 bug 上（见 §6）。

---

## 1. 机器狗完整描述

### 1.1 硬件

| 项 | 内容 |
|---|---|
| 机器人 | 宇树 Unitree AS2 四足机器狗（站立高约 0.6–0.7 m，自重约 20 kg 级） |
| 雷达 | 禾赛 Hesai JT128（机器人自带，ROS 话题名沿用 `utlidar/...livox_mid360` 旧命名） |
| 雷达内置 IMU | 与雷达同一话题前缀，frame 为 `hesai_lidar`；加速度单位 m/s²，实测重力沿 **+y** 方向（雷达系） |
| 机载主机 | NVIDIA Jetson（aarch64，L4T 5.10.104-tegra），系统 Ubuntu；主机名 `ubuntu`；用户 `unitree` |
| 网络 | 主机 IP：`192.168.10.162`（WiFi，浏览器访问 HMI 用）；`192.168.123.18`（机器人内网） |
| 算力 | 8 核 ARM；容器内跑 ROS2 Humble + 定位/规划/控制/HMI 全部节点 |

### 1.2 运行容器（所有 ROS2 节点都在里面跑）

```text
容器名: as2_slam        镜像: as2_slam:humble (基于 ros:humble)    网络: host
挂载:   /home/unitree/ros2_ws        -> /home/unitree/ros2_ws
        /home/unitree/cyclonedds_ws  -> /home/unitree/cyclonedds_ws
        /tmp/.X11-unix               -> /tmp/.X11-unix
用户:   container 内 uid=1000 (unitree)，HOME=/home/unitree
Docker 无 root 直接访问权限，命令一般用: echo "$PW" | sudo -S docker exec -u 1000 as2_slam bash -c "..."
sudo 密码默认 123，可用环境变量 AS2_SUDO_PW 覆盖。
```

**所有 `docker exec` 命令必须带 sudo**（或用户组配置），宿主机 `/home/unitree` 与容器内同路径可见（挂载）。

### 1.3 ROS2 环境（每个新 shell 都要 source）

```bash
source /opt/ros/humble/setup.bash
source /home/unitree/ros2_ws/src/PCT-SCAN-ROS2/install/setup.bash
source /home/unitree/ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml
export LD_LIBRARY_PATH=/home/unitree/ros2_ws/src/PCT-SCAN-ROS2/.deps/install/gtsam-4.2/lib:/home/unitree/ros2_ws/src/PCT-SCAN-ROS2/.deps/install/osqp-1.0.0/lib:$LD_LIBRARY_PATH
```

机器人数据通过原生 DDS（`rt/...`）发布，经 Unitree 的桥接在 ROS2 里表现为普通话题；因此必须 `rmw_cyclonedds_cpp` + 上面的 `CYCLONEDDS_URI`，否则收不到机器人数据。

### 1.4 传感器话题（已验证）

| 话题 | 类型 | 频率 | 说明 |
|---|---|---|---|
| `/utlidar/cloud_livox_mid360` | sensor_msgs/PointCloud2 | ~10 Hz | 原始点云，frame=`hesai_lidar`；52k–80k 点/帧 |
| `/utlidar/imu_livox_mid360` | sensor_msgs/Imu | 145–170 Hz | frame=`hesai_lidar` |

**雷达数据特点（非常重要，是很多匹配问题的根源）：**

- 单帧点云 **近距点极多**：约 50% 的点 < 0.3 m，90% < 0.64 m，最远约 6.5 m；
- 2D 投影后有效墙面点稀疏（0.1 m 体素下约 100–300 个格子），单帧全局匹配歧义大；
- 点云 header 时间戳 = **机器人开机秒数**（例如 `23912.5`），不是 Unix 墙钟（Jetson 墙钟 ~1.79e9）。**混用会导致定位丢帧，见 §6.4**。

### 1.5 底盘控制链路

```text
SCAN 控制器 /cmd_vel (geometry_msgs/Twist)
   -> as2_cmd_vel_udp（容器内 python）把速度打包 UDP:9998 -> 宿主机
   -> sport_raw_bridge（宿主机 C++，LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib）
      通过原生 DDS 发 rt/api/sport/request（api_id 1008，Move）
   -> 机器人运动
```

- 桥日志：`/home/unitree/ros2_ws/as2_nav/data/logs/bridge.log`，正常时打印 `Move(0,0,0) safe ok=N err=0`；
- 机器人趴下（mode=1）时 Move 会报错；站立（mode=3）时正常；
- 读机器人状态（宿主机）：
  `LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib /home/unitree/ros2_ws/as2_nav/host_tools/bin/read_state`
  输出示例 `mode=3 gait=0 pos=(-0.46,-0.31,0.31) err=0`；
- 让机器人站起来（**只由人执行**）：
  `cd /home/unitree/ros2_ws/as2_nav/host_tools/bin && LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib ./sport_req 1002`

### 1.6 关键坐标系 / 外参

- 地图/世界系：`world`（建图时的 IMU 起始系）；
- 机器人本体系：`base_link`；
- 雷达系：`hesai_lidar`；
- **静态外参**（实测，已在 launch 中写死）：
  `base_link -> hesai_lidar`，平移 `(0.283, 0.0, 0.078)`，
  四元数 `(x,y,z,w) = (0.508508, 0.555133, 0.444604, 0.485360)`。
  （含义：雷达相对机身“前上、约 90° 旋转、略微倒装”；A 模式用同一外参，已验证正确）

### 1.7 地图与数据资产（`/home/unitree/ros2_ws/as2_nav/`）

| 路径 | 内容 |
|---|---|
| `data/maps/as2_map_sor_full.pcd` | **主 3D 地图**（373 MB，24,408,976 点，单层办公室，约 9×10 m）；SOR 滤波后 |
| `data/maps/as2_map.pcd` | 原始 3D 地图（383 MB，未滤波） |
| `data/maps/as2_tomogram.pickle` | PCT 全局规划用的静态 tomogram |
| `data/maps/occupancy/as2_occ.yaml/.pgm` | 2D occupancy（0.1 m，G2 的 bbs2d/兜底用） |
| `data/maps/occupancy/as2_occ_fine.yaml/.pgm` | 细分辨率 occupancy（0.05 m，试验用） |
| `data/map.png` / `map_meta.json` | HMI 显示的 2D 地图与分辨率/原点 |
| `data/points.json` | HMI 预置点（起点/桌子等） |
| `data/bags/as2_walk/` | 建图用 rosbag（2.5 GB，只有 cloud+IMU，时间戳为机器人开机秒） |
| `data/logs/` | 全部运行日志 + 一批调试脚本（见 §7.3） |
| `backup/as2_nav_backup_2026-12-02.tar.gz` | 早期备份（无 git，靠 tar 备份） |
| `legacy/` | 636 MB 早期/废弃代码与日志，别改、别依赖 |
| `host_tools/` | 宿主机 C++ 工具：`bin/sport_raw_bridge`、`sport_req`、`read_state`、`sor_filter` 等（`build.sh` 可重编） |
| `scripts/start_nav.sh` | **A 模式启动**（symlink: `~/start_nav.sh`） |
| `scripts/start_nav_lidar.sh` | **B 模式启动**（`~/start_nav_lidar.sh`，尚未完成/未验证） |
| `scripts/stop_nav.sh` | 停止（A/B 都清） |
| `docs/architecture.md`、`docs/pipeline.md`、`docs/super_lio_changes.md` | 早期架构与 Super-LIO 改动记录 |

当前地图**只有一层**；后续目标：多楼层 + 电梯（5 层，单电梯；电梯内冻结定位，到层后对目标层地图重定位）。多楼层尚未开始。

---

## 2. 当前运行状态（交接时刻）

- 机器人：**站立**（mode=3），位置内部里程约 `(-0.46,-0.31)`，**实际朝向约 -45°**；
- **A 模式正在运行**（Super-LIO 定位 + PCT/SCAN/HMI），位姿 `(0.05, 0.24), yaw -42.9°`，`/body_pose` 10 Hz，稳定（10 s 标准差约 5 mm）；HMI 正常：`http://192.168.10.162:8080`；
- 人不允许你发运动指令；机器人导航测试由人操作 HMI；
- 你调试 B 模式时先执行 `bash ~/stop_nav.sh` 停掉 A，再执行 `bash ~/start_nav_lidar.sh` 起 B。**同一时刻只能跑一个模式**（两个启动脚本都会清理另一模式的进程，这是当前约定）。

---

## 3. A / B 两套模式（必须理解，不能破坏 A）

### 3.1 A 模式（已可用，基线，不要改）

```
ros2 launch as2_bringup localize.launch.py
  ├─ super_lio/relocation_node（改过的 Super-LIO：3D 重定位 ICP + ESKF 跟踪）
  │    输入 /utlidar/cloud_livox_mid360(ROS2 话题)、/utlidar/imu_livox_mid360
  │    输出 /lio/odom、/lio/cloud_world、/lio/path、/tf 等
  └─ as2_nav_tools/as2_pose_relay（/lio/odom -> /body_pose）

ros2 launch as2_bringup nav.launch.py
  ├─ pct_planner/planner_node（全局路径）
  ├─ as2_nav_tools/as2_pct_path_relay（/pct_path）
  ├─ scan_planner/scan_planner_node（局部规划；cloud=/lio/cloud_world, sensor_pose=/lio/odom）
  ├─ scan_planner/closed_loop_controller（/cmd_vel）
  ├─ as2_nav_tools/as2_cmd_vel_udp（UDP:9998）
  └─ as2_hmi/hmi_server（网页 HMI）
```

- 启动脚本：`bash ~/start_nav.sh`（内部会等 ICP，约 1–2 分钟，然后等 `/body_pose`）；
- 已发现的启动坑（脚本已自愈）：冷启动时 relocation 节点偶发**收不到点云**（日志停在 `Map init success`，没有 `INIT start...`），脚本会在 30 s 后自动重启 relocation 一次；
- A 模式相关参数：`src/as2_bringup/params/as2_reloc.yaml`（`init_pose` 默认 `[0,0,0,0,0,0]`，映射到真实世界时 base 位姿约 `(0.0,0.2,-95°)`——但每次建图/摆放不同会变）；
- Super-LIO 改动说明：`as2_nav/docs/super_lio_changes.md`。

### 3.2 B 模式（本项目要修的，代码已有 ~90%）

```
ros2 run / 独立进程启动（start_nav_lidar.sh 里全部用独立 python3/二进制 + 日志重定向，不用 ros2 launch）：
  ├─ tf2_ros/static_transform_publisher（base_link -> hesai_lidar）
  ├─ lidar_localization_ros2/lidar_localization_node（3D NDT 定位; 输入 /cloud->原始点云, /imu）
  │    参数: src/as2_bringup/params/as2_localization.yaml + map_path 覆盖
  │    输出: /pcl_pose、/alignment_status、/tf(world->base_link)
  ├─ lidar_localization_ros2/start_lifecycle_node.py（把上面 lifecycle configure+activate）
  ├─ lidar_localization_ros2/global_localization_node.py（G2 全局重定位服务；输入 /filtered_cloud）
  ├─ as2_nav_tools/as2_cloud_filter（原始点云 -> /filtered_cloud：range≥0.8、base z∈[0,2]、voxel 0.1）
  ├─ as2_nav_tools/as2_localization_bridge（/pcl_pose -> /lio/odom + /body_pose；
  │    /filtered_cloud + TF -> /lio/cloud_world（体素 0.1、xyz only，供 SCAN））
  ├─ pct_planner/planner_node、as2_pct_path_relay、scan_planner_node、closed_loop_controller、
  │    as2_cmd_vel_udp、as2_hmi/hmi_server（与 A 模式相同）
```

- B 启动脚本：`scripts/start_nav_lidar.sh`；
- HMI 在 B 模式额外承担“自动重定位”：见 §5.3。

### 3.3 A/B 共享与不同

| 组件 | A | B |
|---|---|---|
| 定位 | super_lio relocation（3D ICP + ESKF） | lidar_localization_ros2（NDT 单帧匹配）+ G2 全局搜索 |
| 定位→导航接口 | super_lio 直接发 /lio/odom、/lio/cloud_world | 必须经 `as2_localization_bridge` 转换 |
| PCT/SCAN/控制器/cmd_udp/HMI | 相同 | 相同（HMI 多一个自动重定位逻辑） |

**要求：B 的修复尽量只动 B 相关文件（`as2_nav_tools`、`as2_hmi`、`as2_bringup/launch/localize_lidar.launch.py`、`as2_bringup/params/as2_localization.yaml`、`start_nav_lidar.sh`、occupancy 生成参数），不要改 `as2_reloc.yaml`、`localize.launch.py`、super_lio 源码、nav.launch.py 的既有节点。** 改 HMI 时注意 A 模式也用它（HMI 同时兼容 A/B：位姿从 `/body_pose` 来，点云从 `/lio/cloud_world` 来）。

---

## 4. 代码地图（文件级）

### 4.1 `src/as2_bringup/`（launch + 参数，本 workspace 自研）

| 文件 | 作用 |
|---|---|
| `launch/localize.launch.py` | **A 模式定位**：super_lio relocation_node + as2_pose_relay |
| `launch/nav.launch.py` | **A/B 共用导航**：pct_planner、pct_path_relay、scan_planner、closed_loop_controller、cmd_vel_udp、hmi。**不要改**（B 要复用） |
| `launch/localize_lidar.launch.py` | **B 模式定位**（当前用 launch 起步，脚本里后来改成独立进程；两者内容需一致）：static TF、lidar_localization_node、start_lifecycle_node.py、global_localization_node.py（参数见下） |
| `params/as2_reloc.yaml` | A 模式 Super-LIO 参数（map_path、init_pose、need_init_frames 等） |
| `params/as2_scan.yaml` | SCAN 局部规划参数：`grid_map.depth_filter_mindist: 0.8`、`double_cylinder_radius: 0.30`、`depth_filter_maxdist: 3.0`、分辨率 0.05 等（近距噪声导致原地转圈的修复参数） |
| `params/as2_controller.yaml` | 闭环控制器：max_vx 0.5、max_vy 0.25、max_vyaw 0.8、finish_dist 0.2 等 |
| `params/as2_localization.yaml` | **B 模式定位参数**：`registration_method: NDT_OMP`、`score_threshold: 6.0`、`ndt_resolution: 1.0`、`ndt_num_threads`、`use_pcd_map: true`、`map_path: .../as2_map_sor_full.pcd`、`set_initial_pose: false`、`use_odom: false`、`use_imu_preintegration: true`、`use_continuous_time_deskew: true`、`publish_tf: true`、帧 world/odom/base_link 等 |

B 模式 launch 里 G2 节点参数（与 `start_nav_lidar.sh` 里一致，改动时两处同步）：

```text
occupancy_yaml      = data/maps/occupancy/as2_occ.yaml
map_path            = data/maps/as2_map_sor_full.pcd
global_search_engine= bbs3d
cloud_topic         = /filtered_cloud
global_frame_id     = world,  base_frame_id = base_link
max_candidates      = 8
sparse_band_min_points = 512
bbs3d_scan_leaf_m   = 0.3
bbs3d_top_k         = 8
bbs3d_min_separation_m = 2.0
bbs3d_num_threads   = 8
enable_registration_scoring   = true
registration_refine_candidates= true
registration_score_gate       = 6.0
ndt_resolution          = 0.5
ndt_scan_voxel_leaf_size= 0.2
ndt_target_voxel_leaf_size = 0.2
ndt_local_map_radius    = 20.0
ndt_max_iterations      = 20
ndt_num_threads         = 2
```

### 4.2 `src/as2_nav_tools/`（本 workspace 自研 Python 工具，`entry_points` 见 setup.py）

| 文件 | 作用 |
|---|---|
| `as2_nav_tools/pose_relay.py` | A 模式：`/lio/odom`(IMU 系) -> `/body_pose`(base)（用外参 T_IB 转换） |
| `as2_nav_tools/pct_path_relay.py` | PCT 关键点 -> `/pct_path`（给 HMI 显示） |
| `as2_nav_tools/cmd_vel_udp.py` | `/cmd_vel` -> UDP 127.0.0.1:9998 |
| `as2_nav_tools/localization_bridge.py` | **B 模式桥**：订阅 `/pcl_pose` 发 `/lio/odom`+`/body_pose`；订阅 `/filtered_cloud` + TF(world<-hesai_lidar) 发 `/lio/cloud_world`（voxel 0.10，xyz only） |
| `as2_nav_tools/cloud_filter.py` | **B 模式过滤节点**：原始点云 -> `/filtered_cloud`（`min_range 0.8`、base 系 z∈[0,2]、voxel 0.10、只 xyz；输出 frame 仍是 `hesai_lidar`，点保留原始坐标） |
| `as2_nav_tools/__init__.py` | 空 |
| `setup.py` | console_scripts 注册 |

### 4.3 `src/as2_hmi/`（网页 HMI，本 workspace 自研）

| 文件 | 作用 |
|---|---|
| `as2_hmi/hmi_server.py` | aiohttp HTTP + WebSocket 后端；rclpy 节点；订阅 `/body_pose`、`/lio/cloud_world`、`/pct_path`、`/filtered_cloud`；发布 `/goal_pose`、`/initialpose`、`/estop`、`/speed_limit`、`/align_*`、`/map_switch`；**自动重定位逻辑在 `_do_relocalize`** |
| `as2_hmi/static/`（v19） | `index.html`、`app.js`、`style.css`；“自动重定位”按钮、状态行、地图/位姿/点云显示 |
| `setup.py` | `hmi_server` console script |

HMI 当前自动重定位逻辑（B 用，A 下无害）：

1. 无位姿且 `/filtered_cloud` 新鲜（<2 s）时自动触发，每 30 s 重试；
2. 调 G2 服务 `/global_localization_node/query`（std_srvs/Trigger），每次尝试发 **3 次查询**，把每查询前 3 个候选按「位置<0.8 m、yaw<20°」聚类投票，权重=票数+0.5×top1 次数；
3. 选最高权重组，发布其平均位姿到 `/initialpose`（**header.stamp 必须用 `/filtered_cloud` 的 header.stamp**，见 §6.4）；
4. 等 2.5 s 校验 `/body_pose` 是否落在候选附近（<0.8 m、<25°）；失败最多 3 轮；
5. 状态字段：`status`（`IDLE`/`NO_POSE`/`RELOCALIZING`）、`reloc_msg`、`relocalizing`；WebSocket 命令：`{"type":"relocalize"}`、`{"type":"switch_map","path":...}`。

### 4.4 `src/lidar_localization_ros2/`（第三方，**源码不要改**，v1.14.0）

上游仓库：https://github.com/koide3/lidar_localization_ros2 （版本 1.14.0，分支/commit 以拉取时为准）。
本机路径 `/home/unitree/ros2_ws/src/lidar_localization_ros2`，未修改源码。关键可执行/脚本：

| 路径 | 作用 |
|---|---|
| `src/*.cpp` | C++ 定位节点（component_*）：订阅 `/cloud`、`/imu`、`/initialpose`、`/map_switch`；发 `/pcl_pose`、`/alignment_status`、`/reinitialization_requested`、TF |
| `scripts/start_lifecycle_node.py` | 生命周期节点 configure+activate（节点名参数，如 `lidar_localization`） |
| `scripts/global_localization_node.py` | **G2 全局重定位服务**；服务 `~/query`(std_srvs/Trigger)、`~/candidates`(PoseArray, transient_local)；引擎 `bbs2d`/`bbs3d`（参数 `global_search_engine`） |
| `scripts/make_bbs_relocalization_attempts.py` | 2D BBS 匹配实现（occupancy 命中打分） |
| `scripts/generate_occupancy_map_from_pcd` | 从 PCD 生成 2D occupancy（参数见 §5.4） |
| `scripts/quickstart.py` | 上游推荐的自动启动 + 全局重定位脚本（未用，可参考其逻辑） |
| `launch/*.launch.py` | 上游 launch（未改） |

### 4.5 `src/ndt_omp_ros2/`（第三方）

从 `koide3/ndt_omp_ros2` humble 分支 clone，未修改。作为 lidar_localization 的 NDT 后端依赖。

### 4.6 `src/super_lio/`（A 模式定位，已修改，**不要动**）

Super-LIO 源码（含 relocation 节点、ESKF、OctVoxMap 等）。改动集中在外参/pose relay/建图存取等，详见 `as2_nav/docs/super_lio_changes.md`。A 模式使用 `relocation_node`。

### 4.7 `src/PCT-SCAN-ROS2/`（第三方，**不要改**）

PCT 全局规划 + SCAN 局部规划 + 控制器（C++）。`install/` 已构建好。仿真/可视化 RViz 配置在 `src/PCT-SCAN-ROS2/src/...`。
它所依赖的 GTSAM/OSQP 在 `PCT-SCAN-ROS2/.deps/install/`，运行时需要 `LD_LIBRARY_PATH`（见 §1.3）。

### 4.8 其他（**不要动/不相关**）

`src/basic`、`src/cloud_sor`、`src/livox_ros_driver2`：早期代码/工具。

---

## 5. B 模式「已实现部分」和「已验证结果」

### 5.1 已验证可用（单独/局部测试）

1. **构建**：`lidar_localization_ros2` + `ndt_omp_ros2` 在 Jetson 上构建成功（注意 aarch64 内存有限，必须 `MAKEFLAGS=-j2`、`--parallel-workers 1`、`-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF`，否则 `cc1plus Killed` OOM）。
2. **给定正确初始位姿时，新定位跟踪正常**：把真值 `(0.39, 0.02, -96.6°)` 作为 `/initialpose` 喂入（用点云 header 时间戳），节点稳定输出 `(0.55, 0.00, -96.5°)`，fitness 0.0007（阈值 6.0），零拒绝，10 s 位姿标准差约 1 cm。
3. **G2 全局搜索 + 细粒度 NDT 打分后 top-1 命中真值**：
   - 配置：bbs3d + `enable_registration_scoring` + 细 NDT（res 0.5 / voxel 0.2 / local_radius 20 / max_iter 40）；
   - 结果：连续 3 次查询 top-1 ≈ `(0.39,-0.04,-97°)`、`(0.38,-0.05,-98°)`、`(0.39,0.40,-98°)`（真值 0.39,0.02,-96.6°）；
   - 用 `bbs2d` 或粗 NDT 打分则候选高度歧义（大量 1.0 平局，位置散布），**不要回退到那种配置**。
4. **HMI 投票式重定位在数据流通时可用**：曾得到 3–4 票一致的位姿 `(0.04,0.23,-89°)`、`(0.09,0.56,-45°)`，与 A 模式（切换到 A 后测得 `(0.05,0.24,-42.9°)`）误差 <0.4 m、2–3°，跟踪稳定。
5. **桥接口可用**：`/pcl_pose` -> `/lio/odom`、`/body_pose`、`/lio/cloud_world` 发布正常（数据通畅时 8–10 Hz）。

### 5.2 决策与设计（已定，不要推翻）

- A/B 两种模式，一次只跑一种，切换用 stop 后起另一套；
- B 的定位主节点沿用上游 `lidar_localization_ros2`（NDT_OMP，模式 A 上游 Mode A：发布 map→base_link TF）；不用 Super-LIO 做 B 的连续跟踪；
- G2 引擎用 **bbs3d**（未来多层楼必需 3D 搜索）+ **细 NDT 打分排序**；occupancy 仍必须提供（G2 要求，bbs3d 兜底用）；
- 全局重定位的多候选一致性投票放在 HMI（`_do_relocalize`），不要新增独立守护进程（早期试过，进程管理复杂易错）；
- 点云过滤参数：`range≥0.8 m`、`base_link z ∈ [0, 2.0] m`、体素 0.10（G2 与桥共用过滤后点云；原始点云只给 NDT 主定位）；
- 世界点云（给 SCAN）必须**过滤/降采样**后再发（近距噪声会让 SCAN 认为机器人在障碍里 → 原地转圈，见 §6.5）。

### 5.3 B 模式启动方式（`scripts/start_nav_lidar.sh` 当前实现）

不用 `ros2 launch`（原因见 §6.1），全部独立进程 + 日志重定向到 `data/logs/`：

```bash
# 清理 → 宿主机 sport_raw_bridge → 定位链 → 导航链 → 等 /body_pose
bash ~/start_nav_lidar.sh
```

内部节点与日志对应：

| 日志 | 节点 |
|---|---|
| `data/logs/tf_static.log` | static_transform_publisher（base_link→hesai_lidar） |
| `data/logs/localizer.log` | lidar_localization_node |
| `data/logs/lifecycle.log` | start_lifecycle_node.py |
| `data/logs/g2.log` | global_localization_node.py |
| `data/logs/filter.log` | as2_cloud_filter |
| `data/logs/loc_bridge.log` | as2_localization_bridge |
| `data/logs/pct.log`、`path_relay.log`、`scan.log`、`ctrl.log`、`cmd_udp.log` | 导航链 |
| `data/logs/hmi.log` | HMI |
| `data/logs/bridge.log` | 宿主机 sport_raw_bridge |

### 5.4 occupancy 生成命令（B 用，重新生成时）

```bash
source /opt/ros/humble/setup.bash && source /home/unitree/ros2_ws/install/setup.bash
ros2 run lidar_localization_ros2 generate_occupancy_map_from_pcd \
  --pcd /home/unitree/ros2_ws/as2_nav/data/maps/as2_map_sor_full.pcd \
  --output-dir /home/unitree/ros2_ws/as2_nav/data/maps/occupancy \
  --map-name as2_occ \
  --resolution 0.1 \
  --obstacle-height-m 0.4 \
  --max-obstacle-height-m 2.0 \
  --min-points-per-cell 2 \
  --inflate-radius-m 0.3 \
  --padding-m 1.0
```

细分辨率试验版：`--map-name as2_occ_fine --resolution 0.05 --inflate-radius-m 0.10`（已生成，G2 曾用其做 bbs2d 试验；bbs3d 用不到也可作为对照）。

---

## 6. B 模式的核心阻塞点（本次会话最重要的发现，按优先级）

### 6.1 【最大问题】冷启动时大点云订阅会「静默失效」

**症状（多节点、多配置复现）：**

- Python 节点（`as2_cloud_filter`、桥、甚至 G2/HMI 的点云订阅）冷启动后能收到 20–40 帧，然后**回调永久停止**，但进程仍在、无报错、话题无数据；
- C++ 的 `super_lio/relocation_node` 同样会中招：日志停在 `[SuperLIO]: Map init success`，**没有**下一行 `INIT start... obs_data size: ...`，进程所有线程为 sleeping（`/proc/<pid>/task/*/stat` 全 S），等 5 分钟也不动；
- 用同样的命令**过一会儿单独重启该节点**，立刻恢复：relocation 重启后马上打印 `INIT start... obs_data size: 200896`，然后约 90 s ICP 收敛；filter 重启后稳定 10 Hz 连续收到点云（60 s 收 460 帧）；
- `ros2 topic hz /utlidar/cloud_livox_mid360` 一直正常（10 Hz），说明机器人侧发布没断；
- 换用 `ros2 launch`、`docker exec -d`、直接 `python3`、`ros2 run` 各种启动方式都会出现；与 TF listener、处理耗时（单帧处理 ≈13–18 ms）无关——纯订阅器测试（不处理）30 s 内持续收 300 帧没问题。

**结论（当前证据）：** 冷启动/早期启动时，CycloneDDS 与机器人原生 DDS 发布者（`_CREATED_BY_BARE_DDS_APP_`）的**大消息（PointCloud2 ~2 MB/帧）订阅可能建立失败或数据路径失效**；节点重启（图已热）即恢复。**尚未找到根因**（可能是 CycloneDDS 配置/共享内存/reader 资源，或 Unitree 原生桥只对后建立的 reader 正常发送）。

**已有规避（A 模式脚本已加，B 也要加）：**

- 启动后检查日志（如 filter 是否有 `in=`、relocation 是否有 `INIT start`），超时没数据就 **kill + 重启该节点一次**；
- 或启动链中延迟 10–20 s 再起点云消费者；
- 若你找到真正根因（例如 CycloneDDS 配置项、QoS、shared memory 关闭/开启），优先修根因，再删掉重启 workaround。

### 6.2 G2 候选质量依赖「细粒度 NDT 打分 + 过滤后的点云」

- 必须 `enable_registration_scoring: true` + `registration_refine_candidates: true`，且 NDT 参数要细（res 0.5、scan/target voxel 0.2、local map radius 20、iter 40 或 20）；
- 输入必须是 `/filtered_cloud`（去近距、高度带、体素 0.1），**不要**直接用原始点云（近距噪声会让匹配退化）；
- 用 bbs2d 或粗打分时，候选会出现大量 `score≈1.0` 平局，位置散布在整张地图，不可用；
- 性能：scan 点数 ~100–300 时单次 query 约 2–40 s（与点数、线程、迭代数有关；bbs3d 的 branch-and-bound + 每候选 NDT 精排都耗时）。HMI 一次重定位（3 查询 × 最多 3 轮）可能 30–120 s，要接受或优化（如降低 `ndt_max_iterations`、`bbs3d_top_k`、`max_candidates`，或用 warm-up 缓存）。

### 6.3 定位主节点需要「初始位姿」才能跟踪

- `as2_localization.yaml` 里 `set_initial_pose: false`：节点启动后**不会自己定位**，必须收到 `/initialpose` 或使用 G2 给出的候选；
- 已验证：给真值 init 后跟踪稳定（见 §5.1）；给错误 init 时 NDT 会「收敛」到错误位姿且 fitness 也很低（地图单层、几何重复，单帧歧义），所以**不能只凭 fitness 判断对错**，必须用 G2 多查询一致性 + 与 A 模式对比校验。

### 6.4 `/initialpose` 的 header.stamp 必须用点云时间戳

- 机器人点云时间戳是**机器人开机秒**（如 23912.5），Jetson 墙钟约 1.79e9；两者混用会被定位节点判定为「扫描早于最新 initialpose」而全部丢弃（日志：`dropping scan stamped ... before the latest initialpose`）；
- 因此 HMI 发布 `/initialpose` 时，`header.stamp` 必须取 `/filtered_cloud`（或原始点云）的 header.stamp；HMI 已经这样实现（`on_filtered_cloud` 里存 `cloud_stamp`），改动时不要破坏。

### 6.5 SCAN 近距噪声导致「原地转圈」

- 症状：设目标后机器人原地转，`nav.log` 出现大量 `[bspline_opt]: First three control points are in obstacles` 和 `Obstacle discovered; emergency stop`；
- 原因：发给 SCAN 的 `/lio/cloud_world` 含机器人身边 0.3–0.5 m 的点 → SCAN 认为起点在障碍里 → 规划失败、原地旋转；
- 已改参数：`as2_scan.yaml` 的 `depth_filter_mindist: 0.8`、`double_cylinder_radius: 0.30`；且 B 模式桥发的世界点云来自 `/filtered_cloud`（已去近距）；
- 验收时检查：目标下发后 `nav.log` 不再出现上述 warning；机器人能直行/到点停。

### 6.6 进程/环境清理的坑

- 每个启动脚本开头都 `pkill -9 -f ...` 清旧进程；**pkill 的 pattern 用字符集写法避免杀掉命令自身**（如 `as2_[b]ringup`、`/relocation[_]node`、`static_transform[_]publisher`），否则 bash -c 的命令行包含 pattern 文本会把自己杀掉，导致清理不完整、残留大量节点（曾出现 28 个重复 `/base_to_lidar_tf` 节点污染图）；
- 排查残留：`sudo docker exec -u 0 as2_slam bash -c 'pgrep -af "relocation|hmi|cloud_filter|planner_node"'`；
- 彻底清理（容器内只跑本项目节点时）：`pkill -9 -f "/opt/ros/humble/bin"` 会把 shell 也匹配掉——同样要用 `[o]pt` 之类写法，或分条执行；
- 若图表被污染（节点重名、TF 重复），先全部清掉再启动，不要带病调试。

### 6.7 A/B 模式切换注意

- 两个 start 脚本都清理全部模式进程，所以**不能同时在跑**；
- 如果将来要同时跑（比如 A 跟踪 + B 全局搜索对照），需要拆分：不同 ROS_DOMAIN_ID/命名空间/TF 前缀，或让 B 只做「G2 查询 + 只读传感器」不发布 TF；这是可选优化，不是当前目标。

---

## 7. 你要做的事（B 模式工作清单，按优先级）

> 原则：先让 B **稳定跑起来（能自动重定位 + 导航）**，再谈优化；每步改完立即用命令验证并把证据写进 `data/logs/`；不要一次大改多个环节。

### 任务 1（P0）：B 模式启动自愈，稳定拿到数据

1. 在 `start_nav_lidar.sh` 里为以下节点加「启动后自检 + 超时重启一次」：
   - `as2_cloud_filter`：日志是否出现 `in=`（≥20 帧）；没有 → kill + 重启；
   - `lidar_localization_node`：正常应看到 `Registration target warm-up` / 后续 `fitness score`；同时 `/pcl_pose` 在收到 initialpose 后应有输出；
   - `global_localization_node.py`：`/filtered_cloud` 有数据后，服务调用返回 `success=True`；
   - `as2_localization_bridge`：`/lio/odom`、`/lio/cloud_world` 有输出；
2. 或更彻底：在启动脚本里等待「第一个点云消费者确认收到数据」后，再启动其余点云消费者；
3. **验收**：`bash ~/start_nav_lidar.sh` 连续 5 次，每次都能在不人工干预下出现 `/body_pose`；`ros2 topic hz /filtered_cloud` ≥ 8 Hz 持续 60 s 不中断；`/pcl_pose` 正常。

### 任务 2（P0）：B 模式自动重定位闭环

1. 起点重定位：HMI 自动重定位（或 WS 命令 `{"type":"relocalize"}`）→ `/body_pose` 出现；
2. 校验：切换 A 模式对比同一位置（stop → start A → 等 ICP → 读 `/body_pose`），B 与 A 的误差应 <0.5 m / 5°（本机已验证过一次 0.4 m / 2–3°）；
3. 任意位置：人把机器人移动 2–3 m（或旋转）后，HMI 点「自动重定位」→ 位姿正确（可用「重新走回起点后对比」验证）；
4. **验收**：3 个不同位置各成功 ≥2 次，无需人工喂初始位姿；失败时 HMI 有明确状态 `reloc_msg`。

### 任务 3（P0）：B 模式导航（需要人配合测试运动）

1. HMI 设 0.5–1 m 目标 → 机器人应正常前进、到点停；不应原地转圈；
2. 检查 `data/logs/nav.log` 无 `First three control points are in obstacles` 刷屏、无 SCAN 反复 `GEN_NEW_TRAJ` 回环；
3. **验收**：连续 3 次短距目标成功（由人确认机器人实际运动正确）。

### 任务 4（P1）：稳定性与工程化

- 冷启动重复性（5 次启动内成功 ≥5/5）；
- 日志/状态可诊断：启动脚本最后打印节点数、位姿、HMI 地址；
- 失败自动恢复：跟踪丢失（`/alignment_status` 非 ok、连续拒绝）→ 自动重新 G2 重定位（可做简单 streak 计数，不要过度设计）；
- 记录最终参数到文档和脚本注释。

### 任务 5（P2，可选，人可能后续要求）

- G2 提速（缓存 scan、减少迭代/候选、线程数、warm-up）；
- 多层楼/电梯：每层地图 + `/map_switch` + 楼层任务层（电梯内冻结定位，门开用目标层地图重定位）；HMI 已有 `switch_map` 接口；
- 地图更新（F2）：重建地图 + 版本化 + `/map_switch` 热切换。

---

## 8. 常用调试命令速查（复制即用）

```bash
# 环境（宿主机 → 容器内命令统一前缀）
RUN='echo 123 | sudo -S docker exec -u 1000 as2_slam bash -c'
ENV='source /opt/ros/humble/setup.bash; source /home/unitree/ros2_ws/src/PCT-SCAN-ROS2/install/setup.bash; source /home/unitree/ros2_ws/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml; export LD_LIBRARY_PATH=/home/unitree/ros2_ws/src/PCT-SCAN-ROS2/.deps/install/gtsam-4.2/lib:/home/unitree/ros2_ws/src/PCT-SCAN-ROS2/.deps/install/osqp-1.0.0/lib:$LD_LIBRARY_PATH'

# 起停（宿主）
bash ~/stop_nav.sh                 # 停 A/B
bash ~/start_nav.sh                # 起 A（默认基线）
bash ~/start_nav_lidar.sh          # 起 B（待修）

# 话题频率
$RUN "$ENV; ros2 topic hz /utlidar/cloud_livox_mid360"
$RUN "$ENV; ros2 topic hz /filtered_cloud"
$RUN "$ENV; ros2 topic hz /lio/odom"
$RUN "$ENV; ros2 topic hz /body_pose"
$RUN "$ENV; ros2 topic hz /pcl_pose"

# 点云单帧（看数据是否在流）
$RUN "$ENV; timeout 8 ros2 topic echo /filtered_cloud --once --field width"

# 机器人状态 / 站立（站立只由人执行）
LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib /home/unitree/ros2_ws/as2_nav/host_tools/bin/read_state
cd /home/unitree/ros2_ws/as2_nav/host_tools/bin && LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib ./sport_req 1002

# 日志
tail -f /home/unitree/ros2_ws/as2_nav/data/logs/{filter,g2,localizer,loc_bridge,nav,localize_old,localize_old2}.log
grep -nE "INIT start|Converged|KF init done" /home/unitree/ros2_ws/as2_nav/data/logs/localize_old*.log
grep -nE "in=|out=" /home/unitree/ros2_ws/as2_nav/data/logs/filter.log

# 进程
echo 123 | sudo -S docker exec -u 0 as2_slam bash -c 'ps -eo pid,etime,args --width 130 | grep -E "relocation|hmi_server|cloud_filter|localization_bridge|global_localization|planner_node|scan_planner_node|closed_loop|cmd_vel_udp" | grep -v grep'

# G2 查询（std_srvs/Trigger）
$RUN "$ENV"'; ros2 service call /global_localization_node/query std_srvs/srv/Trigger "{}"'

# HMI 状态（WebSocket）
$RUN "$ENV; timeout 15 python3 - <<PY
import asyncio, aiohttp
async def main():
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(\"http://127.0.0.1:8080/ws\") as ws:
            m = await ws.receive_json(); print(m.get(\"status\"), m.get(\"pose\"), m.get(\"reloc_msg\"))
asyncio.run(main())
PY"

# 位置/朝向稳定度（脚本在 data/logs/pose_stability.py、ws_watch.py、query_top5.py、pose_test.py、relocalize_once.py 等）
$RUN "$ENV; timeout 20 python3 /home/unitree/ros2_ws/as2_nav/data/logs/pose_stability.py"
```

### 现成的调试脚本（`data/logs/`，都是本次会话写的，可直接复用）

| 脚本 | 作用 |
|---|---|
| `pose_stability.py` | 订阅 `/body_pose` 10 s，打印均值/标准差/最后位姿 |
| `ws_watch.py` | 连 HMI WebSocket 观察 status/pose/goal |
| `pose_test.py x y z yaw_deg` | 用当前点云 stamp 发 `/initialpose`，再观察 `/pcl_pose` 15 s（验证定位器接不接受） |
| `relocalize_once.py` | 调 G2 查询 → 把最优候选发 `/initialpose`（用点云 stamp）→ 打印位姿样本 |
| `query_top5.py` | 调 G2 查询并打印 top 候选（含 score/registration_fitness） |
| `g2_multi_query.py` | 多次查询 + 聚类投票（早期实验） |
| `cloud_filter.py` | 独立版点云过滤（与包内 `as2_cloud_filter` 同逻辑，早期实验用） |
| `gen_occ.sh` / `gen_occ2.sh` | occupancy 生成命令 |
| `build_lidarloc2.sh` | lidar_localization 低内存构建命令 |

---

## 9. 已知限制与注意事项

1. **机器人运动只由人执行**。你能做：读传感器、起停节点、调参、建图/定位、HMI 操作（设目标会让机器人动 —— 由人确认后执行）。任何时候发运动前先问人。
2. **不要改 A 模式相关文件**（§3.3），改 HMI 时要保证 A 模式照常（A 下 HMI 的自动重定位逻辑不会触发，因为 `/body_pose` 一直有）。
3. **不要 git commit**（本项目无 git）；备份用 tar：`as2_nav/backup/`。
4. 改第三方代码（`lidar_localization_ros2`、`ndt_omp_ros2`、`PCT-SCAN-ROS2`、`super_lio`）之前先问人；优先通过参数/包装节点解决。
5. 大改架构（新增守护进程、换定位方案、合并节点）前先问人，并给出「为什么 + 影响范围 + 回滚方式」。
6. `PCT-SCAN-ROS2` 需要 `LD_LIBRARY_PATH`（GTSAM/OSQP），漏了会报 `libmetis-gtsam.so: cannot open shared object file`。
7. 容器内 Python 包用 `/usr/bin/python3`；ROS 环境必须 source（见 §1.3）。
8. 雷达数据近距噪声多：任何用于「匹配/2D 投影/障碍」的点云都建议过滤（range≥0.8、base z∈[0,2]）。
9. 时间戳统一用机器人点云 header.stamp（开机秒），不要混墙钟（§6.4）。
10. 所有节点启动后都应写日志到 `data/logs/`，方便诊断；不要依赖 `ros2 launch` 的屏幕输出（它容易被刷屏阻塞，也是 §6.1 疑似诱因之一）。

---

## 10. 验收总清单（B 模式完成标准）

- [ ] `bash ~/start_nav_lidar.sh` 一条命令启动，无人干预 ≤120 s 内出现稳定 `/body_pose`；
- [ ] 连续 5 次冷启动全部成功（不出现「节点静默收不到点云」）；
- [ ] HMI 自动重定位：起点 + 至少 2 个远处位置，各 ≥2 次成功，位姿与 A 模式相比误差 <0.5 m / 5°；
- [ ] `/pcl_pose` 静止时位姿标准差 <2 cm / 1°，fitness <0.01，无频繁拒绝；
- [ ] 短距导航 3 次成功（人确认实际运动），`nav.log` 无 `First three control points are in obstacles` 刷屏；
- [ ] 切回 A 模式（`stop_nav.sh` → `start_nav.sh`）一切正常，A 的 ICP/位姿/导航未被破坏；
- [ ] 相关启动脚本/参数/日志说明已更新到本文档同目录。

---

## 11. 给接手 AI 的输出要求

1. 先复述你对现状的理解和你要做的 1–3 个最小改动，再动手；
2. 每次改动给出：改了哪个文件、为什么、如何验证、如何回滚；
3. 验证证据（命令 + 输出片段）写进 `data/logs/` 或回复里；
4. 不允许「顺手重构」A 模式或第三方包；
5. 若 30 分钟内无法定位问题，先向人汇报卡点与已排除项，不要连续盲试。

（本文档由上一任 AI 整理，路径/命令均在本机验证过；参数以文件内容为准，若与代码不一致以代码为准。）

---

## 附录：A 模式最新修复（交接前，勿回退）

以下改动已生效并验证，属于 A 模式基线，**修 B 时不要删/改它们**：

1. `src/as2_bringup/params/as2_reloc.yaml`：`lio.output.pub_step: 10 → 1`，世界点云 0.77 Hz → ~8 Hz（SCAN 局部地图不再滞后）；
2. 新增 `src/as2_nav_tools/as2_nav_tools/scan_cloud_filter.py`（入口 `as2_scan_cloud_filter`）：
   `/lio/cloud_world` → 删除机器人水平 0.55 m 内自身点 → `/lio/cloud_world_filtered` → SCAN；
   已接入 `nav.launch.py`（`scan` 的 remap `cloud:=/lio/cloud_world_filtered`）。
   修复了"机器人被自己腿/机身点判成障碍 → 规划 1000 次瞬失败 → 原地不动"；
3. `src/as2_hmi/as2_hmi/hmi_server.py`：新增**卡住看门狗** `stuck_recovery_loop`——
   有目标、未到点、`/cmd_vel` 连续 4 s 无输出 → 自动重发目标（最多 5 次，HMI 显示"卡住恢复：已重发目标（第 N 次）"）；
4. `src/as2_bringup/params/as2_scan.yaml`：`grid_map.double_cylinder_radius: 0.30 → 0.22`（避让绕行圈变小；`depth_filter_mindist: 0.8` 只在深度相机模式生效，lidar 模式无效，别被它误导）；
5. `src/as2_nav/scripts/stop_nav.sh` 已补全新节点清理模式（含 `as2_scan_cloud_filter`），
   注意所有 `pkill -f` 都要用字符集写法（如 `as2_[b]ringup`），否则会把执行命令的 shell 自己杀掉、清理不干净导致新旧节点重复。

