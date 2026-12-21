# 建图标准流程（长期记忆 / 唯一正确方法）

> 本文是 2026-12-05 复核后的**建图标准流程**，替代此前文档中“建图输入 /sor/cloud”的错误描述。
> 一句话：**Super-LIO 直接吃原始点云建图（不要接 cloud_sor 实时 SOR）→ 离线 sor_filter → tomogram / occupancy / 底图。**

---

## 0. 为什么必须是这条流程（历史证据）

| 时间 | 日志 | 做法 | 结果 |
|---|---|---|---|
| 2026-11-16 18:25 | `legacy/logs/superlio_bag5.log` | 回放 `as2_walk` bag，Super-LIO **直接吃原始点云**，未接 SOR | Observe **1178 次（≈10 Hz）**，输出 **as2_map.pcd = 25,085,263 点** ✅ 这就是一直用好用的那张图 |
| 2026-11-16 18:43 | — | `cloud_sor` 节点**才编译出来**（晚于好图） | 好图不可能用过实时 SOR |
| 2026-11-16 18:49 | `legacy/logs/superlio_sor2.log` | 把 SOR 接进实时链路再建图 | Observe 只有 **298 次（≈2.5 Hz）**，输出 `as2_map_from_sor.pcd`（未采用） |
| 2026-11-16 18:56 | — | 对好图做**离线** `sor_filter` | `as2_map_sor_full.pcd`（24,408,976 点）← 实际给定位用的地图 |
| 2026-12-05 | `data/logs/map_test_superlio.log` / `map_test_raw.log` | 复测：方式 A 实时 SOR vs 方式 B 原始点云 | A：Observe **185 次（≈2.2 Hz）**→ 地图发散（坐标 ±几千米）；B：Observe **795 次（≈8.5 Hz）**→ 地图正常 |

**原因**：`cloud_sor` 的 SOR（`mean_k=20`，单帧 7.8 万点）处理不过来，输出只有 ~2 Hz。Super-LIO 是 LiDAR-IMU 紧耦合，输入从 10 Hz 掉到 2 Hz 后，点云/IMU 同步与去畸变异常 → 轨迹发散。
**所以：SOR 只能离线做，不能放进建图实时链路。**

---

## 1. 录制 rosbag（人遥控机器狗）

### 1.1 准备
```bash
echo 123 | sudo -S docker start as2_slam || true      # 容器要在运行
bash ~/stop_nav.sh                                     # 建图前先停导航/定位
```
确认数据在流：
```bash
echo 123 | sudo -S docker exec -u 1000 as2_slam bash -lc '
source /opt/ros/humble/setup.bash
source /home/unitree/ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml
timeout 5 ros2 topic hz /utlidar/cloud_livox_mid360
timeout 5 ros2 topic hz /utlidar/imu_livox_mid360
'
```
正常：点云 ~10 Hz，IMU 150–200 Hz。

### 1.2 录制（后台 + 优雅停止，避免丢 metadata）
```bash
# 开始
echo 123 | sudo -S docker exec -u 1000 -d as2_slam bash -c '
source /opt/ros/humble/setup.bash
source /home/unitree/ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml
mkdir -p /home/unitree/ros2_ws/as2_nav/data/bags/floor2
ros2 bag record -o /home/unitree/ros2_ws/as2_nav/data/bags/floor2/floor2_full \
  /utlidar/cloud_livox_mid360 /utlidar/imu_livox_mid360
'
```
**走完回来停止：**
```bash
echo 123 | sudo -S docker exec -u 1000 as2_slam pkill -INT -f "ros2 bag record"
sleep 3
ls -lh /home/unitree/ros2_ws/as2_nav/data/bags/floor2/floor2_full/
```
- 正常会生成 `metadata.yaml`；**如果没有**（被强杀/非优雅退出），补：
  `ros2 bag reindex <bag目录>`
- 检查：`ros2 bag info <bag目录>`，应看到点云 ≈10 Hz、IMU 200 Hz、时长。
- 体积估算：≈ **1–1.2 GB/分钟**（20 分钟约 20–24 GB；当前磁盘 400 GB 可用，够）。
- 可选压缩（CPU 换空间）：`ros2 bag record --compression-mode file --compression-format zstd ...`

### 1.3 遥控走法（决定建图质量）
- **用宇树官方遥控器/App 手动遥控**（本系统不提供遥控）。
- 从**电梯门口中心、面向楼层内**开始（便于层间对齐/重定位）。
- ≤0.5 m/s，慢转慢停；转弯/进出门前后停 1–2 秒。
- 每个房间/角落都走到，走**连续一遍**，避免反复走同一条路（Super-LIO 无回环检测，重复路线易重影）。
- 避开玻璃/镜子/强反光、人多区域；与障碍保持 0.5 m 以上。
- 单层建议 10–15 分钟（太长会加大收尾合并内存压力）；电量 >50%。
- **电梯内不要建图/不要定位**（封闭金属盒 + 移动平台，LiDAR-IMU 会把电梯运动当自运动）；逐层建图，层间切换。

---

## 2. 离线建图（原始点云直连，方式 B）

### 2.1 参数文件
```bash
cd /home/unitree/ros2_ws
mkdir -p as2_nav/data/maps/floors/floor2
cp src/super_lio/config/hesai_as2.yaml as2_nav/data/logs/floor2_map.yaml
# 输出目录（相对路径会拼到 /home/unitree/ros2_ws/src/super_lio/ 后面 → 最终落在 as2_nav/data/maps/floors/floor2）
sed -i 's#lio.map.save_map_dir: ".*"#lio.map.save_map_dir: "../../as2_nav/data/maps/floors/floor2"#' as2_nav/data/logs/floor2_map.yaml
sed -i 's#lio.map.map_name: ".*"#lio.map.map_name: "floor2_raw.pcd"#' as2_nav/data/logs/floor2_map.yaml
# 关键：输入用 bag remap 后的话题，不是 /sor/cloud
sed -i 's#lio.ros.lidar_topic: ".*"#lio.ros.lidar_topic: "/bag/cloud"#' as2_nav/data/logs/floor2_map.yaml
sed -i 's#lio.ros.imu_topic: ".*"#lio.ros.imu_topic: "/bag/imu"#' as2_nav/data/logs/floor2_map.yaml
grep -E "save_map|save_map_dir|map_name|lidar_topic|imu_topic" as2_nav/data/logs/floor2_map.yaml
```
注意：
- 参数文件必须放在**挂载目录内**（如 `as2_nav/data/logs/`）；容器里的 `/tmp` 与宿主机 `/tmp` 不是同一个。
- 不要起 `cloud_sor`。

### 2.2 启动建图 + 回放 bag
```bash
ENV='source /opt/ros/humble/setup.bash; source /home/unitree/ros2_ws/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml'
BAG=/home/unitree/ros2_ws/as2_nav/data/bags/floor2/floor2_full
PARAM=/home/unitree/ros2_ws/as2_nav/data/logs/floor2_map.yaml
LOG=/home/unitree/ros2_ws/as2_nav/data/logs

# 建图节点（后台，最后用 SIGINT 触发存图）
echo 123 | sudo -S docker exec -u 1000 -d as2_slam bash -c "$ENV; ros2 run super_lio super_lio_node --ros-args --params-file $PARAM > $LOG/floor2_map.log 2>&1"
sleep 3

# 回放 bag：必须 remap！现场机器人仍在发 /utlidar/*，不 remap 会混流
echo 123 | sudo -S docker exec -u 1000 as2_slam bash -c "$ENV; ros2 bag play $BAG --rate 1.0 --remap /utlidar/cloud_livox_mid360:=/bag/cloud /utlidar/imu_livox_mid360:=/bag/imu"

# 回放结束后：SIGINT 存图
echo 123 | sudo -S docker exec -u 0 as2_slam bash -c 'pkill -INT -f "super_lio/[s]uper_lio_node"'
# 等待保存完成（日志出现 Process cace map success）
grep -E "KF init|Map init|Final map size|Process cace map success" $LOG/floor2_map.log | tail
```
验收标准：
- `KF init done` / `Map init done` 正常出现；
- 结尾 `Final map size` 点数合理、**坐标范围不应出现千米级**；
- 日志里 `[Observe] called times` ≈ **10 × 时长（秒）**（例：84 秒 bag ≈ 800 次；若只有一两百次 → 输入有问题）；
- 输出：`as2_nav/data/maps/floors/floor2/floor2_raw.pcd`（+ `PCD/` 分片）。

内存提醒：收尾合并是全量读入内存（Jetson 15 GB）。单层建议 10–15 分钟；如果点数过大/内存吃紧，把 `lio.map.ds_size` 从 0.3 调到 0.4–0.5 再跑，或分段建图后离线合并。

---

## 3. 后处理（每层一套，不覆盖旧图）

```bash
MAPS=/home/unitree/ros2_ws/as2_nav/data/maps/floors/floor2
PCT=/home/unitree/ros2_ws/src/PCT-SCAN-ROS2

# 3.1 离线 SOR（这才是当年好图的做法；注意二进制在 tools/ 下）
# 历史好图 as2_map.pcd(25.09M) → as2_map_sor_full.pcd(24.41M)：只掉了 ~2.7%，说明当年是「只做 SOR、不做体素降采样」，即 voxel=0。
# 语义：sor_filter in.pcd out.pcd [voxel] [meanK] [std]；voxel<=0 表示不做体素降采样。
cd /home/unitree/ros2_ws/as2_nav/tools
LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib ./sor_filter \
  $MAPS/floor2_raw.pcd $MAPS/floor2_sor.pcd 0 20 1.0

# 如果单层原始图太大（比如 >5000 万点 / 内存吃紧），才用体素降采样控制密度：
#   ./sor_filter raw.pcd sor.pcd 0.02 20 1.0
# 注意：pipeline.md 旧文写的“体素 0.05 m”是错的——0.05 会把 4900 万点压到 25 万点，定位地图会太稀。
# 目标密度参考：历史单层定位图约 2400 万点（Jetson 15GB 可用）。
# 实测：4900 万点 SOR-only 约 8 分钟、峰值内存约 5 GB（Jetson 可接受）。

# 3.2 PCT tomogram（必须在 容器内 跑：venv 是容器 Python 3.10；宿主机 python3 是 3.8，会报 No module named 'numpy'）
echo 123 | sudo -S docker exec -u 1000 as2_slam bash -c "$PCT/.venv-tomography/bin/python $PCT/scripts/generate_pct_tomogram.py \
  --input $MAPS/floor2_sor.pcd --output $MAPS/floor2_tomogram.pickle \
  --resolution 0.2 --ground-height -0.65 --interval-min 0.1 \
  --slope-max 0.6 --step-max 0.3 --safe-margin 0.2 --inflation 0.1 --force"

# 3.3 G2 用 2D occupancy（B 模式定位）
source /opt/ros/humble/setup.bash && source /home/unitree/ros2_ws/install/setup.bash
ros2 run lidar_localization_ros2 generate_occupancy_map_from_pcd \
  --pcd $MAPS/floor2_sor.pcd --output-dir $MAPS --map-name floor2_occ \
  --resolution 0.1 --obstacle-height-m 0.4 --max-obstacle-height-m 2.0 \
  --min-points-per-cell 2 --inflate-radius-m 0.3 --padding-m 1.0

# 3.4 网页底图（用参数化工具 tools/make_map_generic.py；老的 make_map.py 是旧图硬编码版）
python3 /home/unitree/ros2_ws/as2_nav/tools/make_map_generic.py \
  --pcd $MAPS/floor2_sor.pcd --out-dir $MAPS --zmin 0.30 --zmax 1.20 --res 0.02
```

每层目录约定：
```
as2_nav/data/maps/floors/floorN/
├── floorN_raw.pcd            # Super-LIO 建图输出（原始）
├── floorN_sor.pcd            # 离线 SOR 后（A/B 定位用）
├── floorN_tomogram.pickle    # PCT 全局规划
├── floorN_occ.yaml/.pgm      # G2 用 2D occupancy
├── map.png / map_meta.json   # HMI 底图（若需要）
└── PCD/                      # 建图分片（可删）
```

---

## 4. 验证清单

1. `floorN_raw.pcd`：点数合理、无千米级 bbox、日志 `Observe` 次数≈10×时长；
2. `floorN_sor.pcd`：点数比 raw 略少（通常 2–5%），形状正常；
3. `floorN_tomogram.pickle`：能生成且 HMI/PCT 加载正常；
4. `floorN_occ`：occupied/free/unknown 统计合理；
5. 用 B 模式加载新图跑 G2 重定位：`fitness < 0.01`、位姿稳定；再对比 A 模式同一位置，误差应在分米级；
6. HMI 底图与真实环境对得上（点击已知位置验证）。

---

## 5. 常见坑（务必记住）

1. **禁止实时 SOR**：`cloud_sor` 单帧太慢（~2 Hz），接进建图链路必发散；SOR 只离线做。
2. **bag 回放必须 remap** 到 `/bag/cloud`、`/bag/imu`；否则与现场机器人 `/utlidar/*` 混流。
3. **参数文件放挂载目录**：容器 `/tmp` ≠ 宿主机 `/tmp`。
4. 存图靠 **SIGINT**（`pkill -INT -f "super_lio/[s]uper_lio_node"`），不是 kill -9；等日志 `Process cace map success`。
5. 录制停止要**优雅 SIGINT**；没有 `metadata.yaml` 用 `ros2 bag reindex` 补。
6. 不覆盖旧图：新图放 `floors/floorN/` 或带日期目录；改名前先备份。
7. 建图前 `stop_nav.sh`；建图时不要同时开导航（CPU/话题冲突）。
8. 每层单独建图；电梯内不建图、不定位；层间靠切图 + 目标层重定位。
9. `pkill -f` 用字符集写法（如 `as2_[b]ringup`、`super_lio/[s]uper_lio_node`），否则会杀掉执行命令的 shell 自己。
10. 单层行走 10–15 分钟；太长注意合并内存（`ds_size` 调大或分段）。
11. **tomogram 必须在容器内跑**（`.venv-tomography` 是容器 Python 3.10；宿主机 python3 是 3.8，`numpy` 缺失会报错）；`tools/gen_tomogram.sh` 直接在宿主机跑也会踩到这个问题。
12. **HMI 底图用 `tools/make_map_generic.py`**（参数化，自动算范围）；`tools/make_map.py` 是旧地图硬编码版，新楼层不要直接用。
13. `tools/sor_filter` 的 `voxel` 参数：`0`=只 SOR（历史做法）；只有点数过大才用 0.02 等小体素。**不要用 0.05**（会把地图压得太稀）。

---

## 6. 参考产物（2026-12-05 实测验证：好方法全链路已跑通）

测试 bag：`as2_nav/data/bags/floor2/floor2_map`（84 s，1.6 GB，821 帧点云 / 16750 帧 IMU）

输出目录：`as2_nav/data/maps/floors/test_bag_raw_20261205_143441/`

| 文件 | 结果 |
|---|---|
| `test_bag_raw.pcd` | ✅ 48,925,423 点 / 747 MB（Super-LIO 原始建图，Observe 795 次≈8.5 Hz，bbox 正常）|
| `test_bag_sor_full.pcd` | ✅ 43,699,965 点 / 667 MB（SOR-only，voxel=0，较 raw 减少 10.7%）|
| `test_bag_tomogram.pickle` | ✅ 184 KB（free cells 2065）|
| `test_bag_occ.yaml/.pgm` | ✅ 120×128@0.1 m（occupied 5249 / free 1305 / unknown 8806）|
| `map.png` / `map_meta.json` | ✅ 495×510，occupied 16017 cells，bbox x[-5.70,4.20] y[-7.80,2.40] |
| `test_bag_sor_voxel0.05_勿用.pcd` | ❌ 错误示范（voxel 0.05 只剩 24 万点，太稀，已改名标记）|

对照（错误示范）：`as2_nav/data/maps/floors/test_bag_20261205_143227/`（实时 SOR 建图，地图发散，勿用）。

旧好图（继续使用，未动）：`as2_nav/data/maps/as2_map.pcd`（25.1M）、`as2_map_sor_full.pcd`（24.4M）。

## 7. 参考产物（旧补充）

- 测试 bag：`as2_nav/data/bags/floor2/floor2_map`（84 s，1.6 GB）
- 方式 A（实时 SOR，错误示范）：`as2_nav/data/maps/floors/test_bag_20261205_143227/`（地图发散，勿用）
- 方式 B（原始点云，正确方法）：`as2_nav/data/maps/floors/test_bag_raw_20261205_143441/test_bag_raw.pcd`
  （48,925,423 点，x −5.8~4.4 / y −11.8~2.2 / z −0.8~3.7；Observe 795 次）
- 旧好图（继续使用，未动）：`as2_nav/data/maps/as2_map.pcd`（25.1M）、`as2_map_sor_full.pcd`（24.4M）
