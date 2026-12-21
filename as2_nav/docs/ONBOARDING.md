# AS2 机器狗导航项目 · 接手教程与工作流

> 读者：会基本电脑操作、没做过机器人/ROS 的人（也就是接手这台机器狗的人）。
> 目的：让你能**独立完成日常使用**（开机、用网页指挥、检查、排查常见故障、收尾），并知道要补哪些知识、遇到问题怎么高效求助。
> 建议阅读顺序：今天先读 §1–§5 并跟着做一遍；一周内补 §3、§9；遇到问题直接查 §5。

---

## 目录

0. 先读这个：三条铁律 + 30 分钟上手
1. 这个项目是什么
2. 系统全景（用「送快递」理解）
3. 你需要懂的知识地图（分级，附学习顺序）
4. 日常工作流（启动 / 网页操作 / 体检 / 停机）
5. 故障排查手册（症状 → 命令 → 原因 → 处理）
6. 两种工作模式 A / B
7. 进阶：建图与换地图
8. 数据与文件管理
9. 学习路径（4 周计划 + 资源）
10. 安全与操作纪律
11. 怎么向人/AI 求助（模板）
12. 接手检查清单
13. 附录：命令速查卡 / 关键文件与参数 / 术语表 / 文档索引

---

## 0. 先读这个

### 三条铁律

1. **机器人运动只能由人决定和执行。** AI/脚本可以帮你启动、定位、规划，但「让它走」的动作（点开始导航、遥控）由你在现场确认场地安全后执行。
2. **先体检再操作。** 每次用之前跑一次 `bash ~/check_nav.sh`，绿灯再用。
3. **出问题先收证据，别乱改。** 把「体检输出 + 最近日志片段 + 你刚做了什么」发给懂的人/AI；不要一次改很多地方。

### 30 分钟上手（今天就做）

1. 登录机器人主机的 Ubuntu（或在你电脑上 SSH 进去），打开终端；
2. 跑体检：`bash ~/check_nav.sh`（当前如果显示 ❌ 是正常的，说明还没启动）；
3. 启动：`bash ~/start_nav.sh`，等约 2 分钟，看到 **「位姿已就绪」** 算成功；
4. 再跑一次 `bash ~/check_nav.sh`，确认全是 ✅，并记下它打印的**网页地址**（形如 `http://xxx:8080`）；
5. 在浏览器打开该地址，看地图和机器狗位置；
6. 用完后：`bash ~/stop_nav.sh`。

> 只要这 5 步能独立完成，你就已经能"安全地使用"这套系统了。剩下的是理解和排障。

---

## 1. 这个项目是什么

### 1.1 一句话

给 Unitree AS2 四足机器狗装上「**知道自己在哪 → 规划一条路 → 绕开障碍走过去**」的能力，并用浏览器网页当遥控/监控台。

### 1.2 现在能做什么

| 能力 | 状态 |
|---|---|
| 在**已经建好的单层办公室地图**内自主导航（设目标 → 自动走过去） | ✅ 可用（A 模式） |
| 在任意位置重新定位（走到别处后让它自己找回自己在哪） | ✅ A 模式下通过「重启定位 + ICP」实现；完全自动版（B 模式）开发到 ~90% |
| 浏览器上位机：地图、位姿、点云、路径、设目标、开始/停止/急停 | ✅ 可用 |
| 局部避障（行人、桌椅等临时障碍） | ✅ 可用（保守、绕行偏大，参数可调） |
| 多层楼 + 电梯（5 层） | ❌ 还没做（后续规划） |
| 地图在线更新（边走边更新地图） | ❌ 还没做（后续规划） |

### 1.3 先混个脸熟（后面会反复出现的词）

- **建图（Mapping）**：让机器狗走一圈，把环境记录成 3D 地图（一个很大的点云文件）。
- **定位（Localization）**：看着当前雷达画面，判断"我在地图的哪个位置、朝哪"。
- **重定位（Relocalization）**：不知道自己在哪时，全局搜索 + 匹配，找回位置。
- **全局规划**：在地图上算一条从起点到目标的大致路线（不碰障碍）。
- **局部避障**：沿着全局路线走的时候，实时躲开突然出现的人/物。
- **控制**：把"往前 0.3 m/s、左转 0.2 rad/s"变成机器狗腿的动作。
- **HMI / 上位机**：网页界面（Web HMI），显示地图、位姿、点云、路径，并下发目标。
- **ICP / NDT**：两种把"当前雷达点云"和"地图点云"对齐的数学方法，算出来的结果就是位姿。
- **fitness（匹配分数）**：对齐得好不好的分数，**越小越好**（0.001 级别是很好；接近/超过 6 就会被判失败）。
- **TF / 坐标系**：机器人系统里所有数据都带"在哪个坐标系下"的标签，TF 负责换算（见 §2.4）。

---

## 2. 系统全景

### 2.1 硬件

| 部件 | 说明 |
|---|---|
| 机器狗 | Unitree AS2 四足机器人 |
| 雷达 | 禾赛 Hesai JT128（装在机器狗背部/头部），自带 IMU |
| 机载电脑 | Jetson（Ubuntu，ARM 64），跑全部算法 |
| 你的电脑 | 通过 WiFi 连同一个路由器，浏览器访问 Jetson 上的网页 |
| 路由器 | 当前 Jetson 连的是 `Cudy-7D6A-5G`（5 GHz），电脑也必须连同一个 WiFi |

### 2.2 软件分层（从下往上）

```text
┌──────────────────────────────────────────────────────────────┐
│  你：浏览器 HMI（地图/位姿/点云/路径/设目标/开始/急停）            │
├──────────────────────────────────────────────────────────────┤
│  网页后端 HMI 服务（as2_hmi）                                    │
├──────────────────────────────────────────────────────────────┤
│  局部规划 + 控制（SCAN 规划器 + closed_loop_controller）          │
│    输入：世界点云（障碍）+ 当前位姿 + 路径                        │
│    输出：/cmd_vel 速度指令                                       │
├──────────────────────────────────────────────────────────────┤
│  全局规划（PCT，读取 tomogram 地图）→ 输出路径                    │
├──────────────────────────────────────────────────────────────┤
│  定位（A 模式：Super-LIO 重定位；B 模式：NDT + G2 全局搜索）        │
│    输入：雷达点云 + IMU                                          │
│    输出：位姿（世界坐标 + 朝向）                                   │
├──────────────────────────────────────────────────────────────┤
│  传感器：/utlidar/cloud_livox_mid360（10Hz 点云）                 │
│          /utlidar/imu_livox_mid360（~150Hz IMU）                 │
├──────────────────────────────────────────────────────────────┤
│  机器人本体：腿控制（sport API，通过原生 DDS）                    │
└──────────────────────────────────────────────────────────────┘
```

### 2.3 「送快递」类比

| 环节 | 机器人对应 | 你要知道的 |
|---|---|---|
| 找自己在哪 | 定位 | 位姿 = 地图上的 x, y + 朝向角 yaw |
| 查地图 | HMI 底图 + 全局规划 | 地图是一个 3D 点云文件；HMI 显示的是俯视 2D 图 |
| 规划路线 | PCT 全局路径 | 只在**建图时已有的静态障碍**上规划 |
| 走路时看路 | SCAN 局部避障 | 实时看新障碍（人、椅子），绕开；保守、绕行大属正常 |
| 踩油门/方向盘 | 控制器 → /cmd_vel → 桥 → 机器狗 | 出问题最先看这里：桥有没有在发指令、机器人有没有报错 |
| 遥控台 | 网页 HMI | 你主要和它打交道 |

### 2.4 坐标与时间（最容易搞混的两个点）

**坐标系（TF）**：

- `world`：地图坐标系（建图时定的原点）；
- `base_link`：机器人身体坐标系（原点在身体中心附近）；
- `hesai_lidar`：雷达坐标系；
- `base_link → hesai_lidar` 的外参是固定的（安装位置/角度），值：
  平移 `(0.283, 0, 0.078)` m，四元数 `(0.508508, 0.555133, 0.444604, 0.485360)`。
- 你在 HMI 上看到的坐标是 `world` 下的 `base_link` 位姿。
- 建图起点处的机器人位姿约为 `(0.0, 0.2, -95°)`（每次建图/摆放会略有不同）。

**时间戳**：

- 机器人发出来的点云/IMU 时间戳是**机器人开机秒数**（例如 `23912.5`），**不是**电脑的系统时间（约 1.79e9 秒）。
- 这套系统里所有涉及"初始位姿/时间戳"的地方都用**点云时间戳**，不要混用电脑时间，否则会出现"扫描被丢弃 / 定位不动"。

### 2.5 关键数据流（记不住没关系，排障时查）

| 话题 | 类型 | 频率 | 作用 |
|---|---|---|---|
| `/utlidar/cloud_livox_mid360` | 点云 | ~10 Hz | 雷达原始点云 |
| `/utlidar/imu_livox_mid360` | IMU | ~150 Hz | 雷达 IMU |
| `/lio/odom` | 位姿里程计 | 3–9 Hz | 定位输出（给 SCAN 用） |
| `/body_pose` | 位姿 | 3–10 Hz | 定位输出（给 HMI 用） |
| `/lio/cloud_world` | 世界系点云 | 2–8 Hz | 障碍点云（世界坐标） |
| `/lio/cloud_world_filtered` | 清洗后世界点云 | 2–8 Hz | 去掉机器狗自身周围的点后给 SCAN |
| `/cmd_vel` | 速度指令 | 100 Hz | 控制器输出 |
| `/goal_pose` | 目标 | 事件 | HMI 下发目标 |
| `/initialpose` | 初始位姿 | 事件 | 重定位/手动给初始位姿 |

---

## 3. 你需要懂的知识地图

> 学习原则：**先会用，再理解，最后才改**。每个知识点都标了"学到什么程度就够"。

### A 级：今天就要会（1–2 小时）

| 知识 | 学到什么程度 | 怎么学 |
|---|---|---|
| Linux 终端基本操作 | `cd/ls/cat/tail/grep`、复制粘贴命令、`Ctrl+C` 停止 | 随便找一篇《Linux 常用命令 30 个》 |
| 跑脚本 | `bash ~/xxx.sh`；知道脚本会自动清理旧进程、等定位 | 读一遍 `~/start_nav.sh` 的注释即可 |
| 看日志 | 会用 `tail -f 文件` 看日志滚动，知道日志在 `as2_nav/data/logs/` | 实操：`tail -f ~/ros2_ws/as2_nav/data/logs/nav.log` |
| 网络/IP | 会看自己电脑 IP、会连 WiFi、会 ping | 已在用 |
| 网页操作 | 会设目标、开始、停止、急停 | §4.2 |

### B 级：一周内理解（每天 30–60 分钟）

| 知识 | 学到什么程度 | 学习材料 |
|---|---|---|
| ROS2 是什么 | 知道它是"机器人软件的操作系统"，程序叫节点，节点之间通过**话题**传消息 | ROS2 官方教程入门部分 |
| ROS2 五个概念 | 节点（Node）、话题（Topic）、参数（Parameter）、TF（坐标变换）、launch（批量启动） | 同上；本机例子：`ros2 topic list`、`ros2 node list` |
| Docker 容器 | 知道算法跑在一个叫 `as2_slam` 的容器里，用 `docker exec` 进去执行命令 | 会用本文档里的命令即可，不必会写 Dockerfile |
| 点云/IMU 是什么 | 点云=一堆三维点；IMU=加速度+角速度 | 任何激光雷达科普 |
| 位姿（pose） | 位置 x,y,z + 朝向（yaw 或四元数） | 本机 HMI 上观察 |

**这一阶段的目标**：看懂 `check_nav.sh` 输出、看懂日志里的关键字、能独立启动/停止。

### C 级：一个月内理解（做项目/调参时学）

| 知识 | 学到什么程度 |
|---|---|
| 定位原理（ICP/NDT、全局重定位） | 知道"把当前点云和地图对齐求位姿"，fitness 越小越好；ICP 需要较好的初始猜测 |
| 滤波/KF（卡尔曼） | 知道定位会融合 IMU 和点云，偶尔会"发散"（位姿飞掉），重启定位可恢复 |
| 全局规划（PCT / tomogram） | 知道它只认静态地图；tomogram 是把 3D 地图变成"可通行性"栅格 |
| 局部规划（SCAN / B 样条） | 知道它实时避障、规划平滑轨迹；障碍会被"膨胀"一定半径；参数影响绕行大小 |
| 控制 | 知道 `/cmd_vel` 的线速度/角速度含义，控制器把轨迹变成速度指令 |

### D 级：用到再学（不用提前看）

CycloneDDS / QoS、ROS2 生命周期节点、B 样条优化数学、Super-LIO ESKF 细节、NDT 算法细节、tomogram 生成算法。

> 学习资源见 §9。

---

## 4. 日常工作流

### 4.1 启动（A 模式，当前默认）

```bash
# 宿主机（机器人上的 Ubuntu）终端里执行：
bash ~/start_nav.sh
```

**它会做什么**（你只需要等）：

1. 启动容器 `as2_slam`；
2. 清理旧进程；
3. 启动宿主机控制桥 `sport_raw_bridge`；
4. 启动定位（Super-LIO 重定位）→ **等 ICP 收敛（约 1–2 分钟）**；
5. 启动导航（PCT、SCAN、控制器、HMI 网页）；
6. 等位姿，打印结果（HMI 地址、机器人状态、节点数量）。

**成功的标志**（屏幕最后几行）：

```
   位姿已就绪
   HMI:    http://<某个IP>:8080
   机器人状态: mode=3 ...
   节点: ...
   完成。
```

- `mode=3` = 站立正常；`mode=1` = 趴着（需要人先让它站起来）；
- 若显示「尚未有定位」：偶尔冷启动会这样，先再跑一次 `bash ~/start_nav.sh`（脚本自带一次自动重试）；还不行看 §5。
- **启动期间机器人不要被人搬动/踢到**，否则定位可能收敛到错误位置。

### 4.2 用网页操作

**第一步：拿到当前正确的网页地址。**

IP 会变（路由器 DHCP），不要背地址，用下面的方法：

```bash
bash ~/check_nav.sh      # 看 [1] 网络地址 和 [6] 网页 HMI
# 或者直接：
hostname -I
```

然后在浏览器打开 `http://<上面某个IP>:8080`。
⚠️ 你的电脑必须连**和机器人同一个 WiFi**（当前是 `Cudy-7D6A-5G`）。
⚠️ 机器人上同时存在旧静态地址（如 `192.168.10.162`），如果浏览器打不开，用 **223.x 开头**那个地址试试（以 `check_nav.sh` 打印为准）。

**页面上你需要的操作：**

| 操作 | 说明 |
|---|---|
| 在地图上点一下 | 设目标点；可拖动设定朝向（可选） |
| 开始导航 | 机器狗开始朝目标走（**确认场地安全后再点**） |
| 停止 | 立即停下（推荐日常用这个） |
| 急停 | 紧急停止（更强制） |
| 自动重定位 | 定位丢失/位姿明显不对时，让它自动找位置 |
| 速度滑条 | 限制最大速度（初次测试建议调小） |

页面上能看到：地图底图、机器狗当前位置/朝向（箭头）、实时点云、规划路径、目标点、状态文字。

### 4.3 健康检查（每天用之前跑一次）

```bash
bash ~/check_nav.sh
```

输出解读（脚本里也有）：

| 段 | 看什么 | 正常值 |
|---|---|---|
| [1] 网络地址 | 记下 IP，网页用这个 | 至少一个非 127 地址 |
| [2] 容器与进程 | 容器运行中、控制桥运行中、节点数量 | 容器✅、桥✅、节点 reloc/hmi/scan/ctrl/pct/filter/relay 各=1 |
| [3] 话题与位姿 | `RATE` 和 `POSE` | odom 3–9 Hz、pose 3–10 Hz、cloud 2–8 Hz；POSE 数值在地图范围内（约 -3~7 m） |
| [4] 机器人状态 | mode | `mode=3`（站立）才是可导航状态 |
| [5] 定位状态 | 最近 ICP | `Converged Succeed`，fitness 0.001 级别 |
| [6] 网页 HMI | http 200 | ✅ 并给出可用网页地址 |
| [8] 结论 | 最后一句话 | ✅ 就绪 / ❌ 按提示处理 |

### 4.4 收尾停机

```bash
bash ~/stop_nav.sh
```

- 它会先给机器人发「零速度」，再杀掉所有节点和控制桥；
- 机器人会保持站立（mode=3）；若要让它趴下/休眠，用宇树官方遥控器或 App（本系统不负责）；
- 停完再跑一次 `check_nav.sh`，确认服务已关闭（可选）。

### 4.5 把机器人挪了位置之后

- **小范围挪动（<0.5 m）**：一般不用管，定位会自动跟上；
- **搬到另一个房间/较远位置**：定位会失效或位姿乱飞 → 直接 `bash ~/stop_nav.sh && bash ~/start_nav.sh` 重新开始（ICP 会重新全局对齐）；
- **搬动/重启后网页打不开**：IP 变了，重新 `check_nav.sh` 拿新地址。

---

## 5. 故障排查手册

> 通用顺序：**先跑 `bash ~/check_nav.sh` 收证据 → 对照下表 → 只做一条处理 → 再体检**。

### 5.1 网页打不开 / 连接超时

1. 在机器人上跑 `bash ~/check_nav.sh`，看 [6] 是否 http 200、[1] 有哪些 IP；
2. 若 [6] 失败 → HMI 没启动，按 §5.3 处理；
3. 若 [6] 成功 → 问题在你电脑网络：
   - 电脑是否连了 **Cudy-7D6A-5G**？（`nmcli -t -f IN-USE,SSID dev wifi list`）
   - 电脑 IP 是否和机器人同一网段？（`ip -4 addr show`，应看到同一前缀，如都 223.3.x.x）
   - 用 `check_nav.sh` 打印的**新 IP**再试（旧 IP `192.168.10.162` 可能已失效）。

### 5.2 网页能开，但没有位姿 / 位姿乱飞（飞到几十米、几百米外）

**现象**：HMI 上方状态不是 IDLE/READY，或机器狗箭头跑出地图、数字很大（如 x=1244）。
**原因**：定位发散（KF 跑飞）或 ICP 收敛到错误位置——这是本系统已知偶发问题。

**处理（由你在终端执行）**：

```bash
# 方法一：整体重启（最简单，约 2-3 分钟）
bash ~/stop_nav.sh
bash ~/start_nav.sh

# 方法二：只重启定位节点（快，约 1-2 分钟；导航节点保持运行）
echo 123 | sudo -S docker exec -u 0 as2_slam bash -c 'pkill -9 -f "/relocation[_]node"'
NAV=/home/unitree/ros2_ws/as2_nav
PCT=/home/unitree/ros2_ws/src/PCT-SCAN-ROS2
ENV="source /opt/ros/humble/setup.bash; source $PCT/install/setup.bash; source /home/unitree/ros2_ws/install/setup.bash; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; export CYCLONEDDS_URI=file:///home/unitree/cyclonedds_ws/cyclonedds.xml"
echo 123 | sudo -S docker exec -u 1000 -d as2_slam bash -c "$ENV; ros2 run super_lio relocation_node --ros-args --params-file /home/unitree/ros2_ws/install/as2_bringup/share/as2_bringup/params/as2_reloc.yaml > $NAV/data/logs/localize_old2.log 2>&1"
# 等约 1-2 分钟，再跑 check_nav 看 Pose 是否回到地图范围
```

**预防**：启动期间不要移动机器人；地面不要有强反光/空旷无特征的地方。

### 5.3 网页打不开且 HMI 进程不在（服务没起来）

```bash
bash ~/check_nav.sh        # 看 [2] 节点数；若 hmi=0
bash ~/stop_nav.sh
bash ~/start_nav.sh
```

若 `start_nav.sh` 报错，看它最后提示 + `data/logs/nav.log` 末尾。

### 5.4 机器人完全不发运动指令 / 不动

依次检查：

1. `bash ~/check_nav.sh`：[4] 机器人 `mode=3` 吗？趴着要人先让它站起来：
   ```bash
   cd /home/unitree/ros2_ws/as2_nav/host_tools/bin
   LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib ./sport_req 1002
   ```
2. 网页上是否**点了"开始导航"**（只设目标不点开始，它不会动）；
3. 是否处于急停/停止状态（页面按钮状态，点"恢复"或重新开始）；
4. 看控制桥日志有没有报错：
   ```bash
   tail -20 ~/ros2_ws/as2_nav/data/logs/bridge.log
   ```
   正常是 `Move(...) ok=N err=0`；如果大量 `err=` 非 0，把日志发给 AI。
5. 若 SCAN 日志出现 `no odom`：定位没输出，按 §5.2 处理。

### 5.5 原地打转 / 不敢走 / 一直"规划失败"

**历史原因已修**：SCAN 曾把机器狗自身（走动时的腿/身体）点云当障碍 → 规划 1000 次失败 → 急停并清目标（表现为"被挡几次就不动了"）。修复包括：
- 世界点云提高发布频率（`lio.output.pub_step: 1`）；
- 新增 `as2_scan_cloud_filter`：SCAN 用的点云先剔除机器狗自身周围 0.55 m 的点；
- HMI 增加"卡住看门狗"：目标还在但 4 秒没有速度指令 → 自动重发目标（最多 5 次，页面会显示"卡住恢复：已重发目标"）；
- 障碍膨胀半径从 0.30 降到 0.22（绕行更小）。

**如果又出现**，看日志关键字：

```bash
grep -c "inside an obstacle" ~/ros2_ws/as2_nav/data/logs/nav.log
grep -c "no odom" ~/ros2_ws/as2_nav/data/logs/nav.log
grep "卡住恢复" ~/ros2_ws/as2_nav/data/logs/nav.log | tail
```
把结果发 AI。

### 5.6 绕障碍绕得很大（比如你站在它前面，它绕一大圈）

**这是这套局部规划器的正常/保守行为**，不是坏掉：障碍会被"膨胀"、轨迹要求平滑，所以它宁可绕大弧也不贴着你走。当前已经把障碍膨胀半径调小到 `0.22`（`as2_scan.yaml` 的 `grid_map.double_cylinder_radius`）。
想更小可继续调到 0.18–0.20（会离人和物更近，注意安全）；想让它更早开始绕，可把 `manager.planning_horizon` 从 3.5 调到 4.5。改完必须重启导航（`stop_nav.sh` + `start_nav.sh`）。

### 5.7 卡住后不动了

- 先看页面提示：若出现"卡住恢复：已重发目标（第 N 次）"→ 系统自己在重试，等几秒；
- 若显示"多次卡住，停止自动恢复"→ 障碍可能真的堵住通道，人工挪开障碍或在页面重新设目标/点自动重定位；
- 仍不动 → 按 §5.2 重启；或直接 `stop_nav.sh` + `start_nav.sh`。

### 5.8 ICP 不收敛 / 启动一直"尚未有定位"

- 首次启动 ICP 需要 1–2 分钟，属正常；
- 若超过 5 分钟：`stop_nav.sh` 后 `start_nav.sh` 重试；
- 检查 `data/logs/localize_old.log` 是否有 `Converged Succeed`；
- 机器人被搬到与地图差异很大的地方（新房间）时，ICP 可能失败——需要新地图或人工给初始位姿（联系维护者）。

### 5.9 容器没起来 / 提示 docker 权限

```bash
bash ~/check_nav.sh     # 看 [2] 容器是否运行中
# 手动启动容器（一般不用）：
echo 123 | sudo -S docker start as2_slam
```

登录用户需要能 sudo；默认密码 `123`（可用环境变量 `AS2_SUDO_PW` 覆盖）。

### 5.10 其它"奇怪现象"的通用处理

1. 完全重启：`bash ~/stop_nav.sh && bash ~/start_nav.sh`（能解决 80% 的偶发问题）；
2. 仍然不行：**不要连续乱试**，收集体检输出 + 日志片段（§11 模板）发给 AI/维护者。

---

## 6. 两种工作模式 A / B

| | A 模式（当前默认，可用） | B 模式（半成品，给工程师/AI 继续做） |
|---|---|---|
| 定位方案 | Super-LIO 重定位（3D ICP + ESKF） | `lidar_localization_ros2`（NDT）+ G2 全局重定位 |
| 启动 | `bash ~/start_nav.sh` | `bash ~/start_nav_lidar.sh`（未完成验证） |
| 日常使用 | ✅ 用这个 | ❌ 先别用 |
| 说明文档 | 本文档 | `docs/PROMPT_FOR_AI_B_MODE.md`（交给其他 AI 的完整提示词/现状/待办） |

**切换方式**：两个启动脚本都会先清理另一种模式的进程，**同一时间只能跑一种**：

```bash
bash ~/stop_nav.sh          # 先停
bash ~/start_nav.sh         # 再起 A（日常用）
# 或（B 模式验证时）
bash ~/start_nav_lidar.sh
```

**不要**同时启动 A 和 B；**不要**在 B 调试时改动 A 用到的文件（`super_lio`、`localize.launch.py`、`as2_reloc.yaml` 等）。

---

## 7. 进阶：建图与换地图

> 建图 = 让机器狗在**新场地**走一圈，生成新的 3D 地图 + 规划地图 + 网页底图。
> 这是一个需要人在现场、约 20–40 分钟的过程，一次性工作；不是每天操作。

**流程概要**（详细命令已写在 `docs/pipeline.md`）：

1. **建图**：用 Super-LIO 的建图模式（参数 `src/super_lio/config/hesai_as2.yaml`，`save_map: true`），点云先经过 `cloud_sor` 滤波；机器狗走遍场地 → 输出 `as2_map_from_sor.pcd`（或 `as2_map.pcd`）；
2. **点云滤波**：`host_tools/bin/sor_filter` 生成定位用地图 `data/maps/as2_map_sor_full.pcd`；
3. **生成 PCT 规划地图（tomogram）**：`tools/gen_tomogram.sh` → `data/maps/as2_tomogram.pickle`；
4. **生成网页底图**：`tools/make_map.py` → `data/map.png` + `data/map_meta.json`；
5. **备份旧地图**（不要覆盖！）→ 用新文件替换 `data/maps/` 和 `data/` 下对应文件 → 重启定位和导航。

**注意**：

- 建图时尽量走慢、走全（每个房间/角落都要覆盖），避免强反光、空旷长走廊（容易漂移）；
- 建图前先 `stop_nav.sh`，建图时不要同时开导航；
- 建图命令目前没有封装成"一键脚本"，需要时找维护者/AI 按 `docs/pipeline.md` 操作；
- 现有的建图 rosbag 在 `data/bags/as2_walk/`（可用于离线复现）；
- 多楼层/电梯场景需要**每层一张地图** + 切换机制（尚未实现，后续规划）。

---

## 8. 数据与文件管理

### 8.1 重要目录

| 路径 | 内容 | 能动吗 |
|---|---|---|
| `/home/unitree/ros2_ws/as2_nav/data/maps/` | 地图（PCD/tomogram/occupancy） | ❌ 别删；改名前先备份 |
| `.../data/maps/occupancy/` | 2D 栅格地图（B 模式用） | ❌ 同上 |
| `.../data/bags/` | 建图数据（2.5 GB） | ❌ 别删（离线复现要用） |
| `.../data/map.png`、`map_meta.json`、`points.json` | 网页底图/标记点 | ⚠️ 可改，改前备份 |
| `.../data/logs/` | 所有运行日志 + 调试脚本 | ⚠️ 可清理旧日志，但出问题时先保留 |
| `.../docs/` | 文档（含本教程） | 可更新 |
| `.../scripts/` | 启动/停止/体检脚本 | ⚠️ 改前备份 |
| `.../host_tools/` | 宿主机 C++ 工具（控制桥等） | ⚠️ 别动，除非要重编 |
| `/home/unitree/ros2_ws/src/` | 所有 ROS2 包源码 | ⚠️ 别乱改，改前问维护者 |
| `.../legacy/` | 旧代码/旧日志归档 | 可忽略，别依赖 |

### 8.2 不能忘的三件事

1. **没有 git**：改代码前先 `cp 文件 文件.bak` 或打 tar 备份（备份目录 `as2_nav/backup/`）；
2. **日志是排查证据**：出问题时不要把 `data/logs/` 整个删掉，先复制一份；
3. **地图是命根子**：新地图做好后先备份旧地图，再替换。

---

## 9. 学习路径（4 周）

> 每天 30–60 分钟即可；目标是能独立维护，不是成为算法专家。

### 第 1 周：会操作

- 读本文档 §1、§2、§4；
- 每天手动启动/停止一次，跑 `check_nav.sh` 并解释每一行；
- 学会看 3 类日志：`localize_old.log`（定位）、`nav.log`（规划/避障）、`bridge.log`（控制）；
- 目标：能处理 §5.1、§5.4、§5.5。

### 第 2 周：懂 ROS2 基础

- ROS2 官方入门教程（Humble）：<https://docs.ros.org/en/humble/Tutorials.html>
  - 重点：Node / Topic / Parameter / Service / Launch；
- 在自己机器或机器人上敲：`ros2 node list`、`ros2 topic list`、`ros2 topic hz <话题>`、`ros2 topic echo <话题> --once`；
- 理解 TF：<https://docs.ros.org/en/humble/Tutorials/Intermediate/Tf2/Tf2-Main.html>；
- 目标：能看懂 `check_nav.sh` 背后每个命令在做什么。

### 第 3 周：懂定位与规划概念

- 定位：读 `docs/super_lio_changes.md`；理解「ICP 需要初始猜测」「fitness 越小越好」「KF 可能发散」；
- 规划：读 `docs/architecture.md`、`docs/pipeline.md`；理解「全局用静态地图、局部实时避障、障碍膨胀」；
- 参数：读 `src/as2_bringup/params/as2_scan.yaml` 每个参数注释含义（不懂的先跳过）；
- 目标：能在被告知"绕大一点/小一点"时改对参数并验证。

### 第 4 周：故障演练

- 人为制造 4 个故障并修复：①网页打不开（换 IP）②位姿乱飞（重启定位）③机器人趴下（站立）④服务没起（重启脚本）；
- 练习"收集证据"：跑体检 + 截日志 + 写清现象；
- 目标：独立处理全部 §5 中的常见故障。

### 学习资源

- ROS2 官方教程（英文，最权威）：<https://docs.ros.org/en/humble/Tutorials.html>
- tf2 教程：<https://docs.ros.org/en/humble/Tutorials/Intermediate/Tf2/Tf2-Main.html>
- 本机 `src/lidar_localization_ros2/`（上游 v1.14.0，含 README/docs，B 模式的核心）
- 本机 `src/PCT-SCAN-ROS2/`（全局+局部规划器，含 README/docs）
- 本机 `src/super_lio/`（A 模式定位，含 README）
- 中文 ROS2 课程/视频（选一个系统课即可，不要同时看好几个）
- 遇到不会的：先问 AI（§11），再查官方文档

---

## 10. 安全与操作纪律

### 机器人安全

- 机器人运动前必须有人在场且确认周围安全（人能随时按遥控器/急停）；
- 第一次测试目标点设近一点（0.5–1 m），速度调小；
- 不要在楼梯口、玻璃门前、人群密集处做无人看护测试；
- 电池：关注电量（用宇树遥控器/App 查看），低电会趴下；充电时不要开导航测试。

### 系统操作纪律

- **不要** `pkill -9 -f python`、`pkill -9 -f ros` 这类宽泛命令（会误杀机器人自己的程序甚至命令自身）；本项目的脚本都用精确匹配，你要清理请直接用 `stop_nav.sh`；
- **不要**改 sudo 密码、网络配置、SSH 配置（会把自己锁在外面）；
- **不要**删除 `data/maps`、`data/bags`、`backup`；
- **不要**在 A 模式正在用时改 `super_lio`、`localize.launch.py`、`as2_reloc.yaml` 等 A 模式文件；
- 要改代码/参数：先备份，一次只改一个，改完立刻验证；不确定的话先问 AI。

---

## 11. 怎么向人/AI 求助（模板）

遇到问题按这个格式发，能极大提高解决速度：

```text
【现象】例如：网页能开，但机器狗箭头在金地图外（x=1244），点开始导航不动
【时间】2026-12-04 16:20 左右
【我刚做了什么】例如：刚跑完 start_nav.sh，等了 2 分钟
【体检输出】把 bash ~/check_nav.sh 的输出整段粘贴
【日志片段】例如：tail -30 ~/ros2_ws/as2_nav/data/logs/localize_old.log
【截图】网页截图（如果有）
```

规则：

- 一次只让 AI 改一个地方；改完立刻验证并反馈；
- 不要说"它坏了"，要说"它做了什么、和预期哪里不同"；
- AI 给的命令，先看懂在做什么（尤其是 sudo、docker、删除类命令）再执行。

---

## 12. 接手检查清单

完成以下勾选，即可认为你能独立接手日常维护：

- [ ] 知道本教程、`PROMPT_FOR_AI_B_MODE.md`、`README.md` 分别是什么
- [ ] 能独立 `start_nav.sh` / `stop_nav.sh`，并知道成功标志
- [ ] 能在网页上设目标、开始、停止、急停
- [ ] 能自己找到当天正确的网页 IP（`check_nav.sh` / `hostname -I`）
- [ ] 能读懂 `check_nav.sh` 输出，判断"是否就绪"
- [ ] 会处理：网页打不开（网络/IP）、位姿乱飞（重启定位）、机器人趴下（站立）、服务没起（重启）
- [ ] 知道地图、日志、备份在哪，知道什么不能删
- [ ] 知道 A/B 两种模式的区别和切换方式
- [ ] 会按模板发起一次求助（现象 + 体检 + 日志）
- [ ] 知道改任何东西前先备份、一次只改一个

---

## 13. 附录

### A. 命令速查卡

```bash
# 启动 / 停止 / 体检
bash ~/start_nav.sh
bash ~/stop_nav.sh
bash ~/check_nav.sh

# 机器人状态（宿主机）
LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib /home/unitree/ros2_ws/as2_nav/host_tools/bin/read_state

# 让机器人站起来（机器人趴下时，由人在现场执行）
cd /home/unitree/ros2_ws/as2_nav/host_tools/bin
LD_LIBRARY_PATH=/home/unitree/sdk_fresh/lib ./sport_req 1002

# 找网页地址
hostname -I

# 看日志
tail -f ~/ros2_ws/as2_nav/data/logs/nav.log        # 规划/避障
tail -f ~/ros2_ws/as2_nav/data/logs/localize_old.log  # 定位（A 模式）
tail -f ~/ros2_ws/as2_nav/data/logs/bridge.log     # 控制桥

# 日志里找关键问题
grep -c "inside an obstacle" ~/ros2_ws/as2_nav/data/logs/nav.log
grep -c "no odom" ~/ros2_ws/as2_nav/data/logs/nav.log
grep "Converged" ~/ros2_ws/as2_nav/data/logs/localize_old.log | tail -3

# 进容器（一般不用）
echo 123 | sudo -S docker exec -it -u 1000 as2_slam bash
```

### B. 关键文件与参数（本次维护后的状态）

| 文件 | 作用 |
|---|---|
| `as2_nav/scripts/start_nav.sh` | A 模式一键启动（含冷启动自愈） |
| `as2_nav/scripts/start_nav_lidar.sh` | B 模式启动（未完成） |
| `as2_nav/scripts/stop_nav.sh` | 停止（A/B 都清） |
| `as2_nav/scripts/check_nav.sh` | 一键体检 |
| `src/as2_bringup/launch/localize.launch.py` | A 模式定位（Super-LIO） |
| `src/as2_bringup/launch/nav.launch.py` | 导航链（PCT/SCAN/控制器/HMI/点云清洗） |
| `src/as2_bringup/params/as2_reloc.yaml` | A 模式定位参数（`pub_step: 1`） |
| `src/as2_bringup/params/as2_scan.yaml` | 局部规划参数（`double_cylinder_radius: 0.22`） |
| `src/as2_hmi/as2_hmi/hmi_server.py` | 网页后端（含自动重定位、卡住看门狗） |
| `src/as2_nav_tools/as2_nav_tools/scan_cloud_filter.py` | 剔除机器狗自身点云（SCAN 用） |

### C. 术语表

| 英文 | 中文 | 一句话 |
|---|---|---|
| Node | 节点 | 一个独立运行的机器人程序 |
| Topic | 话题 | 节点间广播消息的"频道" |
| TF | 坐标变换 | 换算不同坐标系之间的位置/朝向 |
| QoS | 通信质量策略 | 决定消息是可靠送达还是尽力送达 |
| Pose | 位姿 | 位置 + 朝向 |
| Odometry | 里程计 | 位姿输出（通常带漂移） |
| ICP / NDT | 点云配准 | 把两片点云对齐，求出位姿 |
| Fitness | 匹配分数 | 配准好坏，越小越好 |
| Global localization | 全局重定位 | 不知道在哪时，全图搜索找位置 |
| Tomogram | 可通行图 | 3D 地图压缩成规划用栅格 |
| Inflation radius | 膨胀半径 | 障碍外扩的安全距离 |
| /cmd_vel | 速度指令 | 控制器发给机器人的速度 |
| HMI | 上位机/人机界面 | 网页监控台 |

### D. 文档索引

| 文档 | 内容 |
|---|---|
| `README.md` | 项目总览、目录结构、快速开始 |
| `docs/ONBOARDING.md` | **本文档**：接手教程与工作流 |
| `docs/robot_overview.md` | 整机/硬件/能力边界 |
| `docs/architecture.md` | 系统架构与数据流 |
| `docs/pipeline.md` | 建图与地图处理流程 |
| `docs/super_lio_changes.md` | A 模式 Super-LIO 的修改说明 |
| `docs/PROMPT_FOR_AI_B_MODE.md` | B 模式交给其他 AI 的完整提示词/现状/待办 |

---

*本文档随系统更新；如果你发现文档和实际不一致，以实际脚本/代码为准，并通知维护者更新本文档。*
