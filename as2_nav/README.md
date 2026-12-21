# AS2 四足机器人导航系统

Unitree AS2 + 禾赛 JT128 雷达：**建图 → 重定位 → PCT 全局规划 → SCAN 局部规划 → 运动控制**，附带浏览器上位机（Web HMI）。

> **第一次接手？先看 [docs/ONBOARDING.md](docs/ONBOARDING.md)**（零基础接手教程：日常启动/网页操作/体检/故障排查/学习路径）。
> 整机参数、硬件构成、软件分层与能力边界见 [docs/robot_overview.md](docs/robot_overview.md)。

## 目录结构

```
/home/unitree/ros2_ws/as2_nav/
├── README.md               # 本文
├── docs/                   # 整机说明、架构、数据流程、Super-LIO 修改说明
├── data/                   # 运行数据（容器内可见）
│   ├── maps/               # PCD 地图、tomogram、旧数据
│   ├── bags/               # 建图 rosbag
│   ├── map.png             # HMI 底图（俯视）
│   ├── map_meta.json       # 底图坐标元数据
│   ├── points.json         # 标记点（HMI 保存）
│   └── logs/               # 运行时日志
├── host_tools/             # 宿主机工具（需要 sdk_fresh）
│   ├── sport_raw_bridge.cpp    # UDP → 原生 DDS 运动桥
│   ├── sport_req.cpp           # 单次 sport API（站立/停止…）
│   ├── read_state.cpp          # 读机器人 mode/gait
│   ├── read_resp.cpp           # 读 sport 响应码（调试）
│   ├── sor_filter.cpp          # PCD SOR 滤波
│   ├── bin/                    # 编译产物
│   └── build.sh                # 一键编译
├── tools/
│   ├── make_map.py         # PCD → data/map.png + map_meta.json
│   └── gen_tomogram.sh     # PCD → PCT tomogram
├── scripts/
│   ├── start_nav.sh        # 一键启动（宿主执行）
│   └── stop_nav.sh         # 一键停止
├── backup/                 # 重构前代码备份
└── legacy/                 # 归档（早期阶段/弃用/旧日志/旧数据）
```

ROS2 包在 `/home/unitree/ros2_ws/src/`：

| 包 | 内容 |
|---|---|
| `as2_bringup` | launch（localize / nav）+ 参数 |
| `as2_hmi` | 浏览器上位机（后端 + 前端静态文件） |
| `as2_nav_tools` | 位姿中继、PCT 路径中继、cmd_vel UDP 转发 |
| `super_lio` | 定位/建图（第三方，含本项目修改） |
| `PCT-SCAN-ROS2` | PCT + SCAN（第三方，未改源码） |
| `cloud_sor` | 点云 SOR 滤波节点（建图用） |
| `basic` / `livox_ros_driver2` | Super-LIO 编译依赖 |

## 一键启动 / 体检 / 停止

```bash
~/start_nav.sh      # 一键启动（A 模式，等 1~2 分钟出现“位姿已就绪”）
~/check_nav.sh      # 一键体检：容器/节点/话题频率/位姿/机器人状态/网页地址
~/stop_nav.sh       # 一键停止
```

流程：启动容器 → 清理旧进程 → 启动控制桥 → `ros2 launch as2_bringup localize.launch.py`（等待 ICP 收敛）→ `ros2 launch as2_bringup nav.launch.py` → 健康检查。

停止：

```bash
~/stop_nav.sh
```

sudo 密码默认 `123`，可用 `AS2_SUDO_PW=你的密码 ~/start_nav.sh`。

## 使用前提

1. **机器人必须站在建图起点附近**（约地图 `x=0.0, y=0.2`），重定位初值是 (0,0,0)；
2. 机器人需要先站立（damp 状态下运动指令会被拒绝）：
   ```bash
   cd /home/unitree/ros2_ws/as2_nav/host_tools/bin
   LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib ./sport_req 1002
   ```
   启动脚本会检测到趴下并给出提示；
3. 环境与建图时差异过大会导致 ICP 失败/很慢。

## 浏览器上位机

- 地址：`http://<Jetson WiFi IP>:8080`。**IP 会随路由器变化**，用 `~/check_nav.sh` 或 `hostname -I` 查（Jetson 上可能有多个地址，浏览器打不开时换一个试，如 `223.3.x.x` 与 `192.168.10.162` 并存）；
- 你的电脑必须连和 Jetson 同一个 WiFi（当前为 `Cudy-7D6A-5G`）；
- 功能：俯视地图/实时点云/机器人位姿/全局路径/坐标轴原点；
- 操作：左键单击设目标、中键拖动平移、滚轮缩放；
- 朝向：右侧输入 0–360°（留空不约束），到点后自动对准；
- 标记点：记录/编辑（名称、坐标、朝向）/删除/一键设为目标，持久化到 `data/points.json`；
- 按钮：开始导航 / 停止 / 急停 / 解除急停 / 清除目标 / 回到全图。

## 数据流程

见 [docs/architecture.md](docs/architecture.md)；建图与地图处理见 [docs/pipeline.md](docs/pipeline.md)。

## 故障排查（详细版见 docs/ONBOARDING.md §5）

| 现象 | 检查 |
|---|---|
| 页面打不开 | 容器是否运行；8080 是否监听；WiFi 与 Jetson 是否同网 |
| 页面无位姿 | `data/logs/localize.log` 是否 `KF init done` |
| 定位失败 | 机器人是否在起点；日志是否反复 `Global ICP Converged Fail` |
| 有目标不走 | 机器人是否 damp；桥日志是否 `err=0`；是否点了“开始导航” |
| SCAN 不避障 | `data/logs/nav.log` 是否有 `no odom`；下游节点是否在线 |
| 节点异常退出 | nav.launch 对 SCAN/控制器开启了 `respawn`（2 秒自动重启） |
| 位姿飞到地图外（几十/几百米） | 定位发散，重启定位节点或 `stop_nav.sh && start_nav.sh`（见 ONBOARDING §5.2） |
| 被挡几次后不动 | HMI 卡住看门狗会自动重发目标；页面会有“卡住恢复”提示（见 ONBOARDING §5.5/5.7） |
| 绕障碍绕得太大 | 正常保守行为；`as2_scan.yaml` 的 `double_cylinder_radius` 可调（当前 0.22） |

## 已知限制

- A 模式（Super-LIO）启动时 ICP 约 1–2 分钟，偶发 KF 发散（位姿飞走），重启定位即可恢复；
- 机器人被搬到与地图差异很大的位置时需要重新建图或人工初始位姿；
- 地图为静态 tomogram，新建障碍仅靠 SCAN 局部避障；
- B 模式（lidar_localization + G2 全局重定位）尚在开发，说明见 [docs/PROMPT_FOR_AI_B_MODE.md](docs/PROMPT_FOR_AI_B_MODE.md)；
- 多层楼/电梯、地图在线更新尚未实现。

## 最近维护记录（2026-12-04）

- 世界点云发布频率提高（`lio.output.pub_step: 1`），局部地图更新从 ~0.8 Hz 提升到 ~8 Hz；
- 新增 `as2_scan_cloud_filter`：剔除机器狗自身周围的点，避免 SCAN“把自己当障碍”原地打转；
- HMI 新增“卡住看门狗”：有目标但 4 s 无速度指令时自动重发目标（最多 5 次）；
- SCAN 障碍膨胀半径 `0.30 → 0.22`，避让圈子更小；
- 新增一键体检脚本 `~/check_nav.sh` 和本目录 `docs/ONBOARDING.md`。

## 归档说明

`legacy/` 保存重构前代码：早期 RViz/Realsense/探针工具、已弃用的 ROS 桥与手动对准脚本、旧日志、旧数据。仅在需要追溯时参考，正常运行不依赖其中的文件。重构前完整备份见 `backup/`。
