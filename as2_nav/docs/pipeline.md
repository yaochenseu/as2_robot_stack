# 建图与地图处理流程

> ⚠️ 2026-12-05 修正：**建图必须用原始点云直接喂 Super-LIO，不要接 `cloud_sor` 实时 SOR**（SOR 太慢 ~2 Hz，会导致轨迹发散）。
> 完整、正确的建图标准流程见 **`docs/mapping_workflow.md`**（长期记忆）。本文件只保留简要摘要。

## 1. 建图（Super-LIO）

- 参数：`/home/unitree/ros2_ws/src/super_lio/config/hesai_as2.yaml`
  - 点云用**原始点云**（bag 回放时 remap 到 `/bag/cloud`，避免与现场机器人数据混流）；
  - `save_map: true`，输出 `as2_map.pcd`（原始图，未滤波）；
- 建图 rosbag：`data/bags/as2_walk/as2_walk_0.db3`（2.5 GB，含点云/IMU）；
- 历史验证：好图 `as2_map.pcd`（25,085,263 点）来自纯点云建图，Observe 1178 次（≈10 Hz）。

## 2. 地图滤波（SOR，必须离线做）

```bash
cd /home/unitree/ros2_ws/as2_nav/tools
# 历史做法：只做 SOR，不做体素降采样（voxel=0）；好图 25.09M → 24.41M（-2.7%）
LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib ./sor_filter \
  ../data/maps/as2_map.pcd ../data/maps/as2_map_sor_full.pcd 0 20 1.0
```

参数：`voxel`（<=0 表示不降采样）、meanK 20、std 1.0。
**旧文写的“体素 0.05 m”是错的**：0.05 会把 4900 万点压到 25 万点，定位地图会太稀；只有单层点数过大（>5000 万/内存吃紧）时才用 `0.02` 等小体素适当降密度。
定位使用 `as2_map_sor_full.pcd`。

## 3. PCT tomogram

```bash
~/ros2_ws/as2_nav/tools/gen_tomogram.sh
```

对应参数：resolution 0.2、ground-height -0.65、interval-min 0.1、
slope-max 0.6、step-max 0.3、safe-margin 0.2、inflation 0.1；
输出 `data/maps/as2_tomogram.pickle`。

## 4. HMI 底图

```bash
python3 ~/ros2_ws/as2_nav/tools/make_map.py
```

取 PCD 高度带 z∈[0.30, 1.20] 投影为俯视 PNG（0.02 m/像素），输出
`data/map.png` 和 `data/map_meta.json`（原点/分辨率/范围）。

## 5. 数据清单

| 文件 | 用途 |
|---|---|
| `data/maps/as2_map.pcd` | 原始建图（383 MB） |
| `data/maps/as2_map_sor_full.pcd` | SOR 后地图（373 MB，定位用） |
| `data/maps/as2_tomogram.pickle` | PCT 规划用 |
| `data/maps/PCD/scans_*.pcd` | 建图分段原始数据（973 MB） |
| `data/bags/as2_walk/` | 建图 rosbag（2.5 GB） |
| `data/map.png` / `map_meta.json` | HMI 底图 |
