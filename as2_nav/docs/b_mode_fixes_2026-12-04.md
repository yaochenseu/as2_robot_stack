# B 模式（lidar_localization_ros2 + G2）修复与验证总结（2026-12-04）

本文记录 AS2 机器人 B 模式定位与导航栈的根因修复、修改清单、验证结果及回滚方式，供后续维护与实车联调参考。

---

## 1. 已解决的根因问题

### 1.1 冷启动 PointCloud2 静默丢帧（UDP 接收缓冲区过小）
- **根因**：宿主机内核默认 `net.core.rmem_max=212992`（208 KB），而 `/utlidar/cloud_livox_mid360` 单帧 `PointCloud2` 约 2 MB 并触发 IP 分片，导致 CycloneDDS 在 `lidar_localization_node` 与 `as2_cloud_filter` 上出现数万次 UDP `RcvbufErrors`。
- **修复**：在 `start_nav_lidar.sh` 容器检查后提高宿主机内核接收缓冲与分片重组阈值：
  ```bash
  echo "$PW" | sudo -S sysctl -w net.core.rmem_max=26214400 net.core.rmem_default=8388608 net.ipv4.ipfrag_high_thresh=67108864 >/dev/null 2>&1 || true
  ```
- **效果**：UDP `RcvbufErrors` 降为 0。

### 1.2 G2 全局搜索歧义度高与 NDT 耗时问题
- **根因**：`bbs3d_min_level_res_m=0.5` 分辨率过粗导致大面积 `bbs_score=1.0` 并列；`ndt_local_map_radius=20.0` 为每个候选重复裁剪并构建 NDT 靶点图，耗时高。
- **修复**：在 `start_nav_lidar.sh` 与 `localize_lidar.launch.py` 中同步调整为精细 3D-BBS + 全图一次构建 NDT 参数：
  - `bbs3d_min_level_res_m=0.2`、`bbs3d_scan_leaf_m=0.2`
  - `bbs3d_top_k=16`、`max_candidates=16`、`bbs3d_min_separation_m=1.5`、`bbs3d_num_threads=4`
  - `ndt_local_map_radius=0.0`、`ndt_max_iterations=40`

### 1.3 HMI `/initialpose` 话题冲突与墙钟时间戳污染
- **根因**：点击「开始导航」时 `hmi_server.py` 的 `publish_start()` 会向 `/initialpose` 发布 Unix 墙钟时间戳，导致 B 模式下 `lidar_localization_node` 被错误重置并因时间戳跳变丢弃后续基于机器人运行时钟的扫描帧。
- **修复**：
  - `hmi_server.py` 新增参数 `pct_start_topic`（默认 `/initialpose`，保持 A 模式 100% 兼容）；`publish_start()` 改用 `self.pub_pct_start`。
  - `start_nav_lidar.sh` 为 `pct` 传入 `-p start_topic:=/pct_start_pose`，为 `hmi` 传入 `-p pct_start_topic:=/pct_start_pose`，彻底隔离定位重定位与规划起点。

### 1.4 HMI 重定位校验与丢定位自动恢复
- **修复**（`hmi_server.py`）：
  - `_query_once(topn=5)` 增加 `res.message` JSON `candidates` 兜底解析，避免偶发漏收 `/global_localization_node/candidates`。
  - `_cluster()` 保留并平均 `z` 坐标；`_publish_xyz_yaw()` 下发完整 `(x, y, z, yaw)`。
  - `on_pose()` 解析并保存 `roll`/`pitch`（弧度）。
  - `_pose_matches(..., after_t=...)` 按顺序校验：新位姿时间戳 `t > after_t + 0.3`、机体水平（`|roll| < 25°` 且 `|pitch| < 25°`）、位置/航向一致（`< 0.8 m`、`< 25°`），以及当 `/alignment_status` 新鲜（`< 2.0 s`）时 `fitness_score < 0.05`。
  - `_do_relocalize()` 依次验证前 3 个投票聚类（`clusters[:3]`）。
  - 订阅 `/alignment_status`（`DiagnosticArray`）与 `/reinitialization_requested`（`Bool`）（`RELIABLE + TRANSIENT_LOCAL`）；`auto_relocalize_loop()` 仅在 `/filtered_cloud` 新鲜（`<= 2.0 s`，B 模式独占，不影响 A 模式）时，针对无位姿、位姿停滞 `> 5 s`、姿态翻滚（`|roll| > 35°` 或 `|pitch| > 35°`）、`reinit_requested` 或 `bad_align_streak >= 15` 自动触发重定位。

### 1.5 启动时序、旧进程清理与 SCAN 鬼影障碍防护
- **修复**（`start_nav_lidar.sh`）：
  - 第 2 步增加 A 模式进程清理：`/relocation[_]node`、`as2_pose[_]relay`、`as2_scan[_]cloud[_]filter`。
  - 第 5 步先清理旧 B 模式日志，等待 `lidar_localization` 激活完成（轮询 `localizer.log` `"Activating end"` 或 `lifecycle.log` `"active"`，最长 60s）再启动 `filter` / `g2` / `loc_bridge` 与导航节点。
  - 新增 `check_filter` 连续接收校验（8s 内捕获 `in=` 并等待 3s 确认递增），异常时自动重启 `as2_cloud_filter` 一次；等待 `g2.log` 出现 `"global localization service ready"` 后再启动 `loc_bridge`。
  - 第 6 步补充 `as2_scan_cloud_filter`（`robot_radius:=0.55`），并将 `scan_planner_node` 的 `cloud` 重映射为 `/lio/cloud_world_filtered`（与 A 模式 `nav.launch.py` 一致，防止自身点云产生鬼影障碍）。
  - `start_node()` 使用 `exec $2`，消除冗余 `bash -c` 父进程，使末尾 `pgrep -cf`（括号转义形式）各节点计数精确为 `1`；等待 `/body_pose` 扩展至 `40 × 3s` 并修正提示日志路径为 `$LOG/localizer.log / $LOG/hmi.log`。
  - 确保软链接 `/home/unitree/start_nav_lidar.sh -> /home/unitree/ros2_ws/as2_nav/scripts/start_nav_lidar.sh`。

### 1.6 桥接节点与点云过滤节点 QoS/日志优化
- `localization_bridge.py`：`/pcl_pose` 订阅 QoS 改为 `QoSProfile(depth=10, reliability=RELIABLE, durability=TRANSIENT_LOCAL)`，匹配 `lidar_localization_node` 发布端；增加 `n_pose`（第 1 帧及每 200 帧）和 `n_out in (1, 20)` 启动诊断日志。
- `cloud_filter.py`：增加 `self.n_in in (1, 10)` 日志输出，便于冷启动健康检查快速确认收包。

---

## 2. 修改文件清单与保护边界

**已修改文件（共 5 个）：**
- `/home/unitree/ros2_ws/as2_nav/scripts/start_nav_lidar.sh`（及软链接 `/home/unitree/start_nav_lidar.sh`）
- `/home/unitree/ros2_ws/src/as2_bringup/launch/localize_lidar.launch.py`
- `/home/unitree/ros2_ws/src/as2_hmi/as2_hmi/hmi_server.py`
- `/home/unitree/ros2_ws/src/as2_nav_tools/as2_nav_tools/localization_bridge.py`
- `/home/unitree/ros2_ws/src/as2_nav_tools/as2_nav_tools/cloud_filter.py`

**严格未修改的 A 模式与第三方包：**
- A 模式配置与启动：`as2_reloc.yaml`、`localize.launch.py`、`nav.launch.py`、`start_nav.sh`、`src/super_lio/*`
- 第三方包：`src/lidar_localization_ros2/*`、`src/ndt_omp_ros2/*`、`src/PCT-SCAN-ROS2/*`

---

## 3. 验证结果（2026-12-04）

验证日志路径：
- `/home/unitree/ros2_ws/as2_nav/data/logs/b_mode_coldstart_verify.log`
- `/home/unitree/ros2_ws/as2_nav/data/logs/ab_switch_verify.log`

核心实测结果：
1. **连续 5 次 B 模式冷启动（`bash ~/start_nav_lidar.sh`）**：
   - **5/5 全部成功**，每次总耗时约 74 s。
   - 宿主机 UDP `RcvbufErrors` = **0**。
   - 全部 9 个节点进程计数均为 `1`（`loc`, `g2`, `bridge`, `filter`, `scan_filter`, `hmi`, `pct`, `scan`, `ctrl`）。
   - G2 均为 3 票一致重定位收敛，位姿 `(0.49–0.50, 0.42, -0.33, yaw -94.8°)`，配准 `fitness = 0.00040–0.00048`。
   - 10 s 静止位姿标准差 `4 mm × 2 mm`；`/filtered_cloud`、`/body_pose`、`/lio/cloud_world_filtered` 话题频率稳定在约 `10 Hz`。
2. **A 模式回归与 A↔B 切换对比**：
   - A 模式位姿 `(0.439, 0.414, -0.345, yaw -95.0°)`，B 模式相对 A 模式偏差 **5.6 cm / 0.2°**（远优于 `< 0.5 m / 5°` 目标）。
   - A 模式下 HMI 正常工作且不触发 B 模式重定位（`reloc=False`）。
   - A→B 直接切换无任何 A 模式残留进程。

---

## 4. 待人工现场验收项目

以下项目需要人工在现场看护下完成（不适合纯脚本无人执行）：
1. 控制机器人站立并移动至 **至少 2 个不同远端位置**，在 HMI 点击「自动重定位」，确认多点位 G2 重定位准确率与收敛时间。
2. 在 HMI 中选点并执行 **3 次短距离自主导航测试**，观察路径规划（PCT）、局部避障（SCAN）、`as2_scan_cloud_filter` 近身滤除及运动控制闭环表现。

---

## 5. 回滚说明

如需回退本次改动：
1. 若 `/home/unitree/ros2_ws/as2_nav/backup/` 下存在对应备份，直接还原这 5 个文件；或通过 `git checkout` / 手动恢复 `start_nav_lidar.sh`、`localize_lidar.launch.py`、`hmi_server.py`、`localization_bridge.py`、`cloud_filter.py`（重点还原 `pct_start_topic` 与脚本启动参数）。
2. 在容器内重新编译相关 ROS2 包使 `install/` 生效：
   ```bash
   colcon build --packages-select as2_nav_tools as2_hmi as2_bringup
   ```
