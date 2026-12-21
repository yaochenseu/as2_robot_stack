# follow_ant: Unitree As2 间歇观测与速度呼吸主动伴随（算法 + MuJoCo 3D 仿真与调优）

本目录实现了面向 **Unitree As2 + Hesai 128 线前向半球雷达 + RealSense D455 + 2 Hz 弱 UWB + SCAN-Planner** 的 v2 **间歇观测、速度呼吸与共形可达误差包络主动伴随** 算法与 MuJoCo 3D 闭环验证平台。

## 一、核心机理、评测指标与实机对齐参数

- **v2 速度呼吸（Speed Breathing）+ 共形可达误差包络（Conformal UQ）**：
  - 将“机器人前向看路”保留为逐帧硬安全底线，而将“机器人看人”松弛为有界不确定度下的间歇观测；
  - 3 方程共形可达误差包络 $U(t)$（分岔调制运动学扩散 + 2 Hz 弱 UWB 牵引绳防多径门控 + 在线分位数追踪 $q_k$ + 双人体半径防串号预算归一化）输出 $u(t)\in[0,1]$ 与动态防碰膨胀半径 $r_{\text{unc}}(t)$；
  - 期望伴随角在用户前侧舒适巡航位（默认 `65°`）与正侧雷达观测位（默认 `101°`）间连续速度呼吸调制，沿平行直线温和降速完成雷达扫掠校准，在切线跟踪约束下兼顾用户前侧自然视野与目标误差有界可控。
- **权威文献对齐评测指标体系**：
  - `ASR`（无碰撞完成率）与 `盲区违规`（SCAN-Planner 双圆柱扫掠与后向盲区移动审计）；
  - `TVR(Hesai)`（Hesai 128 线前向半球目标可见率）与 `ID Acc`（2 Hz 高噪 UWB 滑窗门控身份准确率）；
  - `EstRMSE(m)` / `EstP95(m)`（因果主人定位均方根误差与 95 分位误差）；
  - `|θ_h|(°)`（相对主人朝向角均值，LBGP ICRA 2021 / Leisiazar 2023 / Repiso IJRR 2020）；
  - `Sisbot C_V`（归一化视线代价 $(\theta_h/180^\circ)^2$，遮挡记 `1.0`，Sisbot et al., IEEE T-RO 2007）；
  - `HFOV-95°` / `HFOV-60°`（NASA-STD-3001 Vol.2 人体水平外周 `±95°` 与双眼重叠 `±60°` 无遮挡覆盖率）；
  - `TinTPerson` / `TinPrivate`（Follow-Bench / Hall 1966 Proxemics：主人表面距在 `[0.45, 1.20] m` 个人区占比与路人 `< 0.45 m` 私密区侵入率）；
  - `Jerk(m/s³)`（Follow-Bench 离散世界速度二阶导数均值，度量轨迹平顺度）；
  - `Conformal Coverage`（Angelopoulos et al., NeurIPS 2023 Conformal PID：盲窗重捕实测误差落入 $r_{\text{unc}}$ 包络的经验覆盖率）。
- **6 个室外结构化评测场景**：
  1. `open_plaza_turns`：开阔广场树柱避障、平滑转弯与停步转体交互；
  2. `narrow_corridor_reentry`：1.45 m 窄通道单列退让与宽阔广场外弧重入；
  3. `corner_occlusion`：L 型建筑墙角彻底遮挡后的面包屑安全追迹与原地重捕；
  4. `crowd_crossing`：5 名路人交叉及 0.85 m 贴身擦肩的 UWB 防串号检验；
  5. `comprehensive_outdoor`：开阔广场 → 人群擦肩 → 窄道单列 → 外弧重入 → L 型拐角 → 停步转体全流程综合场景；
  6. `junction_sudden_stop`：3.5 m 树篱步道中段突发停步 → T 型岔路口双侧敞开 → 左转 90° 支路验证场景（检验 UWB 弱牵引绳、分岔扩散与共形覆盖率）。
- 平台本体：`../unitree/unitree_mujoco/unitree_robots/as2/as2.xml`（SCAN-Planner 双圆柱半径 `0.25 m`、偏置 `±0.18 m`）
- 激光雷达：Hesai 128 线（实测 `base_link -> hesai_lidar`：`[0.283, 0, 0.078]`、下俯 `7.7°`，10 Hz，安全区 `±88°` / 边缘 `±95°`）
- 头部深度相机：RealSense D455（`[0.315, 0, 0.152]` 平视，RGB `±43.0°` / Depth `±43.5°`）
- UWB（`rt/uwbstate`）：`2 Hz`，距离扰动 `±20%`，角度扰动 `±10%`（`±18°`），5% 多径离群跳变，3.5 s 时间对齐滑窗 Huber+相关性门控 + 弱牵引绳超额监测
- 底层避障执行：SCAN-Planner 切线跟踪为主模式（`holonomic_yaw=False`），并保留逐帧硬约束 v1 切线基线与开阔斜行+窄道切线模式（`holonomic_yaw=True`）对照

## 二、目录结构

- `mv_follow/types.py`：共享数据结构（含 `UncertaintyOutput`）与 As2 实机及 v2 速度呼吸参数配置（`MVConfig`）
- `mv_follow/local_map.py`：2D 占据栅格、距离场、LOS、通道净宽、单侧敞开增量、6 个室外结构化场景与 SiT 室外轨迹读取
- `mv_follow/sensors.py`：Hesai 128 线 / D455 / 2 Hz UWB 传感仿真壳与非对称分级感知（EKF 惯性外推保持 + 时间对齐滑窗门控 + UWB 弱牵引超额监测）
- `mv_follow/uncertainty.py`：3 方程共形可达误差包络评估器 $U(t)$（分支扩散、抗多径 UWB 牵引门控、在线 Conformal PID 分位数校准）
- `mv_follow/executor.py`：SCAN-Planner 双圆柱局部避障与切线/全向执行器及扫掠碰撞、盲区违规审计
- `mv_follow/planner.py`：CTRV 三假设因果预测、自适应前瞻、速度呼吸连续调角与动态不确定度防碰过滤、按需回瞥、窄道单列与外弧重入、四状态恢复机
- `mv_follow/baselines.py`：纯后随 / 正前随 / 固定侧点（ETH）基线、v1 逐帧硬约束切线基线与 v2 消融配置
- `mv_follow/ros_adapter.py`：对接 ROS1 SCAN-Planner（`/move_base_simple/goal`）与 As2 `rt/uwbstate` 的薄适配层
- `mujoco_sim/scene_builder.py`：加载真实 `as2.xml`，构建室外 3D 场景与实测外参 `Hesai128Raycaster`（`mj_ray`）
- `mujoco_sim/sim_env.py`：MuJoCo 3D 闭环运行器（含权威 HRI/Proxemics/RPF/Conformal 指标）与 4 画面视频录制（叠加实时因果估计位姿与共形不确定度圆 $r_{\text{unc}}$）
- `mujoco_sim/run_mujoco_eval.py`：一键执行 6 场景 CRN 调优、12 组横向/消融对比、MuJoCo 3D 实景验证（含双视频录制）与 SiT 室外人群评测
- `tests/`：单元测试（感知、不确定度、地图、执行器、基线、规划器）
- `results/`：评测报告（`benchmark_report.md`、`benchmark_results.json`）、综合演示视频（`as2_speed_breathing_v2.mp4`、`as2_speed_breathing_keyframes.png`）与 T 型路口突停专项视频（`as2_junction_sudden_stop_v2.mp4`、`as2_junction_sudden_stop_keyframes.png`）

## 三、常用运行命令

```bash
# 1. 运行全部单元测试
/home/yzc/miniconda3/envs/piper_mujoco/bin/python -m unittest discover -s /media/yzc/F/DOGcode/my/follow/follow_ant/tests -v

# 2. 运行完整 6 场景 v2 CRN 调优 + 12 组对比 + MuJoCo 3D 验证 + 双视频生成 + SiT 室外评测
MUJOCO_GL=egl /home/yzc/miniconda3/envs/piper_mujoco/bin/python /media/yzc/F/DOGcode/my/follow/follow_ant/mujoco_sim/run_mujoco_eval.py --seed 42
```
