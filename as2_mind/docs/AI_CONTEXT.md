# AI Context — As2 Robot Stack (public snapshot, 2026-12-21)

> 单文件上下文：项目说明 + 代码库现状 + tour-memory 需求。完整仓库：https://github.com/yaochenseu/as2_robot_stack

## 阅读顺序
1. 本文件（README + CODEBASE_STATUS + TOUR_MEMORY_REQUIREMENTS）
2. 代码：as2_mind/（Agent+仿真）、follow_ant/、as2_nav/、src/（ROS 2）
3. 其他文档：as2_mind/docs/USER_COMMANDS_AND_USAGE.md、HARDWARE_SYNC_CHECKLIST.md、map_fidelity/

---

# As2 Robot Stack — public code snapshot

Temporary public snapshot (2026-12-21) of our Unitree As2 + PiPER X robot code, shared for code review / solution design.

## Contents

- `as2_mind/` — embodied agent stack on the robot:
  - `as2_mind/` — System 2 (deepseek-flash tool loop) + System 1 RUA visual-action loop, VENOM memory (SQLite EPM), ECM tools, perception helpers, voice/text IO.
  - `sim/` — MuJoCo simulator (`sim_daemon.py`), scenes (`scenes/`), real-map assets (`slam_maps/`), map/scene builders.
  - `config/` — `mind_config.yaml`, `calibration.json` (no secrets).
  - `scripts/`, `tests/`, `docs/`, `pyproject.toml`.
- `follow_ant/` — companion/leash follow service (`as2_follow_host`), person vision node, reactive/leash controllers, local planner (`mv_follow`), MuJoCo eval harness, tests.
- `as2_nav/` — navigation ops scripts, docs, host tools, data.
- `src/` — ROS 2 packages used by the stack: `as2_nav_tools`, `as2_hmi`, `as2_bringup`, `basic`, `cloud_sor`, `lidar_localization_ros2`, `ndt_omp_ros2`, `PCT-SCAN-ROS2`, `super_lio`, `livox_ros_driver2`.
- `third_party_versions.txt`

Useful docs:

- `as2_mind/docs/CODEBASE_STATUS.md` — current codebase & runtime status.
- `as2_mind/docs/TOUR_MEMORY_REQUIREMENTS.md` — tour-memory requirement brief.
- `as2_mind/docs/USER_COMMANDS_AND_USAGE.md` — commands and manual usage.
- `as2_mind/docs/HARDWARE_SYNC_CHECKLIST.md` — real-dog sync notes.
- `as2_mind/docs/map_fidelity/` — map-vs-point-cloud comparison images.

## Not included in this snapshot

- Credentials: `as2_mind/config/secrets.env` (API keys) and any tokens/keys — excluded.
- Dev environment / caches: `as2_mind/.venv/`, `__pycache__`, `.pytest_cache`.
- Runtime data: `as2_mind/data/` (model weights, SQLite memory, evidence videos/images, traces, eval outputs), `follow_ant/results/` (videos), `as2_mind/docs/hardware_photos/`.
- **DualMap** — third-party project (Apache-2.0, github.com/Eku127/DualMap), cloned separately and not part of this repository.
- The full private backup (with `.venv` and runtime data) remains in the private repository `unitree_dog`.

## Notes

- Shared as-is for review/discussion; code is our own except vendored third-party components under `src/` and `follow_ant/` (each retains its own license).
- Sim scenes reference meshes under `sim/assets/` and model weights / data normally kept outside this snapshot; the full runnable environment lives on the robot workstation.

---

# 当前代码库与运行现状（2026-12-21）

> 只描述机器上现在有什么代码、怎么组织、跑成什么样，不涉及目标/需求/限制。

## 1. 机器与环境

- Ubuntu 22.04.5，ROS 2 Humble，Python 3.10，RTX 4060 Ti 8GB；磁盘：`/` 剩约 13G、`/media/yzc/F` 约 16G、`/media/yzc/E` 约 4.6G。
- conda/venv：
  - `/home/yzc/as2_mind/.venv`：as2_mind 与仿真运行环境（torch 2.0.1+cu118、ultralytics 8.2.0、open3d 0.18、transformers 4.38、groundingdino 可 import、cv2 4.8）；
  - `miniconda3/envs/piper_mujoco`：同上的另一份环境（9.8G）；
  - `miniconda3/envs/sa`：torch 2.5.1+cu124、ultralytics 8.4.41（`from ultralytics import YOLOE` 可用）、open3d 0.19；
  - `miniconda3/envs/sam2`：torch 2.5.1+cu121、hydra（未装 `sam2` 包）；
  - `miniconda3/envs/calib`、`dynamic_gestures`；
  - `EmbodiedHarness/envs/vision`：torch 2.9.1+cu128、transformers、sam2、cv2 5.0。
- 现有相关权重：`as2_mind/data/models/yolov8n-pose.pt`；`EmbodiedHarness/models/sam2.1-tiny/sam2.1_hiera_tiny.pt`；`EmbodiedHarness/models/groundingdino/groundingdino_swint_ogc.pth`。YOLOE、DINOv3 的权重未下载（EEH 文档标为 optional）。

## 2. 代码库清单

| 路径 | 内容 | 规模/版本 |
|---|---|---|
| `/home/yzc/as2_mind` | 主工程：AS2 + PiPER 的 Agent 栈 + MuJoCo 仿真 + 测试/脚本/文档 | 非 git 仓库；Python 约 7.4k 行（as2_mind）+ 5.3k 行（sim）+ 6.0k 行（tests）；通过备份仓库保存 |
| `/media/yzc/F/DOGcode/my/follow/follow_ant` | 跟随/视觉/控制服务（`as2_follow_host`、`mv_follow`、`mujoco_sim`、`tests`） | 非 git；测试约 109 项 |
| `/home/yzc/as2_ros2_ws_backup` | ROS 2 工作区与备份（`as2_nav_tools`、`as2_hmi`、`as2_bringup`、`basic`、`cloud_sor`、`lidar_localization_ros2`、`ndt_omp_ros2`、`PCT-SCAN-ROS2`、`super_lio`、`livox_ros_driver2`；含 `as2_mind`、`follow_ant` 副本与 `.venv`） | git 私有仓库 `unitree_dog`，HEAD `621c119`（2026-12-21） |
| `/media/yzc/E/DualMap` | DualMap（RAL 2025）克隆 | git `157235e`（2026-01-01，main 最新）；仅源码，`3rdparty/mobileclip` 子模块为空，未建环境/权重/结果；`output/preview` 只有 5 张演示图 |
| `/media/yzc/D/1A_yao_projects/DualMap` | 同一 commit 的副本（CRLF/权限差异，内容与 E 盘一致） | 无额外改动 |
| `/media/yzc/F/DOGcode/my/piper/EmbodiedHarness` | Embodied Harness（EEH）：现代感知 + 空间记忆 + 导航/探索的 AS2+PiPER harness（另有副本 `/home/yzc/eeh-phyeeh`） | git `f47353f`（2026-11-05） |
| `/media/yzc/E/dimos` | dimos（Dimensional OS）仓库，含 YOLOE/GroundingDINO/SigLIP2 等模块 | git `2dc2660e6d`（2026-12-14） |
| `/media/yzc/E` 其余 | BUILD2 点云与地图产物等 | — |

## 3. as2_mind（主工程）代码现状

### 3.1 模块结构

| 模块 | 文件 | 作用 |
|---|---|---|
| 入口/CLI | `as2_mind/main.py` | 加载 `config/mind_config.yaml` 与 `secrets.env`；创建 MemoryEPM、Blackboard、Arbiter、Timeline、ECM、REA Runtime、RUA Loop、Stroll Supervisor、Talker、可选语音；交互循环 `/status` `/memory` `/timeline` `/basket` `/stroll start|stop|status` `/help` `/quit` |
| 慢脑（System 2） | `core/runtime_rea.py` | deepseek-flash 工具循环；工具：`run_visual_skill`、`remember_visual_object`、`record_verbal_claim`、`query_memory`、`remember_fact`、`remember_person`、`record_playbook`、`navigate_to`、`manage_mission` 等；把 `MemoryEPM.build_prompt_summary()` 注入提示词 |
| 快脑（System 1 RUA） | `core/rua_loop.py` | 视觉-动作闭环（deepseek-flash 多模态）；工具集：`get_rgbd`、`pixel_to_3d`、`get_world_snapshot`、`move_arm_eef`、`move_arm_joints`、`set_gripper`、`move_base_relative`、`pick_at_3d`、`press_elevator`、`return_arm_obs`、`inspect_basket`、`place_in_basket`、`retrieve_from_basket`、`remember_visual_object`；默认步数上限 7（可配 1~12）；按 JudgeGate 校验首尾帧 |
| 仲裁/租约 | `core/arbiter.py`、`core/blackboard.py`、`core/timeline.py` | 通道/租约（`/tmp/as2_motion_lease.json`，owner 为 FOLLOW/NAV 等）、世界状态、折叠事件时间线 |
| 伴随监督 | `core/stroll_supervisor.py` | `/stroll` 启停；VLM lookahead（2s）、手势/看手机识别、主人 reid（用 person_memory 外貌 + UWB）、CHANG 状态等 |
| 工具执行层 | `ecm/robot_ecm.py` | 注册 27 个工具：`get_rgbd`、`pixel_to_3d`、`get_world_snapshot`、`move_arm_eef`、`move_arm_joints`、`set_gripper`、`move_base_relative`、`sport_action`、`navigate_to`、`stop_navigation`、`switch_floor`、`save_waypoint`、`follow_uwb`、`stop_follow`、`pick_at_3d`、`press_elevator`、`return_arm_obs`、`inspect_basket`、`place_in_basket`、`retrieve_from_basket`、`remember_visual_object`、`record_verbal_claim`、`query_memory`、`remember_fact`、`remember_person`、`record_playbook` 等 |
| 记忆 | `memory/memory_epm.py` | SQLite（`data/memory.sqlite`，WAL）；8 表：`episodic_events`、`person_memory`、`object_memory`、`semantic_facts`、`basket_inventory`、`route_memory`、`playbooks`、`skill_registry` |
| 感知辅助 | `perception/shm_reader.py`、`pixel_to_3d.py`、`spatial_prompts.py` | 读 `/dev/shm/as2_head_rgbd.bin` / `as2_wrist_rgbd.bin`；像素+深度→相机/世界坐标；空间提示图 |
| IO | `io/talker.py`、`io/qwen_realtime_voice.py` | 文本/语音路由（L0 状态、急停、System2）；Qwen Realtime 适配 |
| 模型客户端 | `providers/llm_client.py` | deepseek-flash / 多模态客户端，含代理环境变量处理 |
| 配置 | `config/mind_config.yaml`、`config/secrets.env`、`config/calibration.json` | 模型/语音/端点（HMI 8080、follow 8090、arm 8091、web 8088）/SHM/路径/运行时/stroll |
| 脚本 | `scripts/start_stroll_stack.sh`、`start_mind.sh`、`owner_ctl.sh`、`start_sim.sh`、`check_health.sh`、`verify_calibration_parity.py` | 起停仿真栈、起 Agent、控制主人/路人、健康检查、标定核对（40 项） |
| 测试 | `tests/`（6 个文件） | `test_challenger_regressions.py`、`test_core_unit.py`、`test_stroll_supervisor.py`、`test_stroll_6_scenarios.py`、`test_live_e2e.py`、`test_live_multiturn_stress.py`（cat1–cat5） |
| 文档 | `docs/USER_COMMANDS_AND_USAGE.md`、`HARDWARE_SYNC_CHECKLIST.md`、`map_fidelity/`、`TOUR_MEMORY_REQUIREMENTS.md`、`CODEBASE_STATUS.md` | 使用/真狗同步/地图保真对比图等 |

### 3.2 记忆行为（按代码）

- 写入入口：`remember_visual_object`（ECM 工具 → `MemoryEPM.record_visual_object`），条件：相机看到 + 给出 x,y,z + confidence ≥0.45；Commit-Before-Replace（同物位置移动 ≥0.35m、或距上次 >600s、或口头断言介入、或 `force` 才更新；否则 `skipped_unsurprising`）；`visual_*` 与 `verbal_*` 分列，口头 `record_verbal_claim` 不覆盖视觉；`remember_fact` 写 `semantic_facts`；抓放/取回更新 `basket_inventory`；每轮任务结束写 `episodic_events`、`route_memory`、`playbooks`；伴随模式会写 `person_memory`（主人外貌）。
- 读取入口：`build_prompt_summary(current_floor, robot_xy)`（物品前 10 条按离机器人距离排序、人物、背篮、偏好/禁忌、playbook），注入 REA 与 RUA 提示词；`/memory` 打印该摘要；`query_memory` 工具可按名称/别名查全量；别名表含 `green_bottle`、`blue_cup`、`red_hot_cup`、`yellow_banana`、`medicine_box`、`soup_can`、`f5_medicine_bottle`、`f5_glasses_box`、`f5_banana` 等。
- 当前数据库行数（2026-12-21）：`episodic_events` 6、`person_memory` 1（owner 外貌 verified=1）、`object_memory` **0**、`semantic_facts` 0、`basket_inventory` 0、`route_memory` 6、`playbooks` 1、`skill_registry` 0。6 条 episode 中有 4 条“看茶几”类任务为 `partial`（达到最大视觉闭环步数）。
- 代码里没有“导航/伴随/巡游时自动采集并写 object_memory”的路径；object_memory 只由 `remember_visual_object` 写入。

### 3.3 仿真（`sim/`）

- `sim/sim_daemon.py`（约 3.1k 行）：MuJoCo 场景加载与步进；HMI WebSocket 8080；Web 面板 8088（追尾/主人第一视角/2D SLAM 地图/头部/腕部，含 WASD 控制主人脚本）；Arm/NPC/状态 HTTP 8091（`/arm/*`、`/sim/npc_pose`、`/sim/robot_pose`、`/sim/barrier_state`、`/sim/udp9998_stats` 等）；头部/腕部 SHM RGB-D（15Hz 640×480）；真实 follow 桥（UDP 9997/9998/9996）；yolov8n-pose 人物检测节点（systemd 外由脚本拉起）。
- 场景：`sim/scenes/floor1_scene.xml`、`floor5_scene.xml`（真实重建地图，含墙/桌子/道具/电梯/主人/路人）、`stroll_floor1_hybrid.xml`（真实一层 + 可动主人/路人）、`stroll_corridor.xml`、`stroll_doorway.xml`、`stroll_glass_barrier.xml`。
- 地图：`sim/slam_maps/floor1|floor5/{map.png, nav_occ.npy, nav_occ_walls.npy, map_meta.json, points.json}`；`sim/build_slam_scenes.py`（Ground-First 三合一建图 + 墙盒 + 场景生成）；`sim/virtual_human_assets.py`（主人/路人 articulated 模型与巡游场景生成）；`sim/make_map_generic.py`、`sim/calibration_parity.py` 等。
- 已知场景对象（代码内真值）：一层客厅茶几 (-3.2,1.6) 上 `blue_cup`、`red_hot_cup`、`green_bottle`、`yellow_banana`；南厅边桌 (-5.6,-23.5) 上 `medicine_box`、`soup_can`；五楼休息桌 (4.2,-2.4) 上 `f5_medicine_bottle`、`f5_glasses_box`、`f5_banana`；主人/路人 articulated；电梯 `elevator_f1` / `elevator_f5`。

### 3.4 当前运行状态（2026-12-21 15:25）

- 仿真栈进程（PID 657451 sim_daemon、657513 vision_person_node、657515 follow_service）处于 **`T`（被 SIGSTOP 暂停）**状态，端口 8080/8088/8090/8091 仍占用；场景 `stroll_floor1_hybrid.xml`（真实一层地图）。
- Agent 进程（`as2_mind.main`）未运行。
- 最近一次测试记录：离线 81 passed；标定/模型核对 40/40；follow_ant 109 passed；as2_nav+HMI 71 passed；真实图场景 6 通过；cat4（跨楼层导航/电梯/急停/伴随）94s 通过；7 场景重跑 6 passed + 场景 1 单独重跑通过（在线模型随机性）。

## 4. follow_ant 代码现状

- `as2_follow_host/`：`follow_service.py`（HTTP 服务 8090：`/follow/start|stop|rua/state|rua/intent` 等）、`host_runtime.py`（跟随状态、租约/参数）、`vision_person_node.py`（YOLOv8-pose、D455 SHM → 人物检测与 UWB/相机外参换算 → UDP 9997）、`leash_lead_controller.py`、`reactive_controller.py`、`person_pose_geometry.py`、`calibrate_camera_extrinsic.py`。
- `mv_follow/`：`planner.py`、`executor.py`、`local_map.py`、`sensors.py`、`uncertainty.py`、`ros_adapter.py`、`baselines.py`、`types.py`。
- `mujoco_sim/`：`sim_env.py`、`scene_builder.py`、`run_mujoco_eval.py`。
- `tests/`：9 个测试文件（executor/baselines、host_service、leash_lead_controller、pose_geometry+rua、planner、reactive_controller、uwb_defense、scan_planner_bridge、sensors_map）。
- 与 as2_mind 的接口：租约文件 `/tmp/as2_motion_lease.json`（`seq`/owner）；as2_mind 通过 8090 HTTP 控制 follow；仿真里 follow_service 用 UDP 9998 发速度、9997 收视觉人物、9996 收传感器桥。

## 5. as2_nav / ROS 2 工作区现状

- `src/` 下包：`as2_nav_tools`（导航工具/电梯 FSM/航点）、`as2_hmi`（HMI Web 服务）、`as2_bringup`、`basic`、`cloud_sor`、`lidar_localization_ros2`、`ndt_omp_ros2`、`PCT-SCAN-ROS2`、`super_lio`、`livox_ros_driver2`。
- `as2_nav/data/maps/floors_registry.yaml`：楼层注册模板，含 floor1/floor5 的 PCD/Tomogram/占据图路径与电梯等待/按按钮/出梯位姿（例如 floor1 `wait_pose_xyyaw [2.20,-21.40,1.67]`、`press_btn_pose_xyyaw [2.10,-20.50,1.67]`；floor5 `[1.75,-0.10,3.14]`、`[1.30,0.05,3.14]`）。
- 与 as2_mind 的接口：HMI WS `ws://127.0.0.1:8080/ws`、状态 HTTP；电梯 `press_elevator`/`switch_floor`；地图/航点由 `as2_mind` 侧 `config/calibration.json` 与 `sim/slam_maps/*/points.json` 同步。

## 6. DualMap 代码现状（`/media/yzc/E/DualMap`）

- 纯源码（102MB，含 resources 图/文档）；commit `157235e`；`3rdparty/mobileclip` 为空子模块；无 conda `dualmap` 环境、无模型权重、无地图结果；`output/preview/` 只有 5 张 640×360 演示图。
- 关键文件：
  - `dualmap/core.py`：`Dualmap` 主循环（关键帧、`sequential_process`/`parallel_process`、检测队列+映射线程、`end_process`、actions 文件监控、路径整合）；
  - `applications/runner_ros.py` + `utils/runner_ros1.py|runner_ros2.py|runner_ros_base.py`：ROS1/2 输入（rgb/depth/odom 同步、`ApproximateTimeSynchronizer` 0.1s、camera_info、压缩/非压缩、位姿 `world_RPY @ (odom @ extrinsics)`、20s 无数据触发 end_process）；
  - `applications/runner_dataset.py` + `utils/dataset.py`：Replica/ScanNet/TUM RGB-D/self_collected 数据集模式（关键帧 stride/时间、`relative_pose`、TUM `rgb/*.png` + `depth/*.png` + `groundtruth.txt` + `png_depth_scale`）；
  - `utils/object_detector.py`：YOLO-World（文本类表）+ MobileSAM + FastSAM + Filter + MobileCLIP（图像/文本加权 0.7/0.3）+ mask 深度点云/DBSCAN/AABB + 布局点云/墙；`is_low_mobility`（CLIP 原型 vs lm/hm 文本）；
  - `utils/tracker.py`：Local 匹配 = 点云重叠（FAISS 0.02m）+ CLIP 余弦（阈值 1.2）；Global 匹配 = 2D bbox 交叠（0.8）；
  - `utils/local_map_manager.py`：Local 状态机（`active_window_size=10`、`stable_num=8`、`max_pending_count=5`、LM/HM、`on` 关系、split）、`create_global_observation`、局部 RRT 路径；
  - `utils/global_map_manager.py`：Global 融合、`save_map/load_map`（每物体 `<uid>.pkl`）、`find_best_candidate_with_inquiry`（CLIP 余弦 + related_objs）、全局路径（2D 占据栅格 + Voronoi + Dijkstra）；
  - `utils/navigation_helper.py`：`LayoutMap`（深度点云→墙/自由空间）、`NavigationGraph`、Voronoi、RRT、平滑；
  - `utils/object.py`/`types.py`：`LocalObject`/`GlobalObject`/`LocalObservation`/`GlobalObservation`、序列化字段；
  - `utils/visualizer.py`：Rerun 封装；
  - `applications/offline_local_map_query.py`：加载 `map/*.pkl` + `layout.pcd`，Open3D 窗口按键查询（F 文本查询、C 语义色、R RGB 等）；
  - 配置：`config/system_config.yaml`（模型：`yolov8l-world.pt`、`mobile_sam.pt`、`FastSAM-s.pt`、`MobileCLIP-S2`；关键帧 0.5s/0.1m/3°；mobile 阈值等）、`runner_ros.yaml`、`runner_dataset.yaml`、`query_config.yaml`、`actions.yaml`、`support_config/{demo,mobility}_config.yaml`、`class_list/*.txt`（gpt_indoor_general 100 类、hm3d300_classes_ycb 含 bottle/cup/banana 等）、`data_config/ros/self_collected.yaml`（topic：`/camera/rgb/image_raw`、`/camera/depth/image_raw`、`/camera/pose`、`/camera_info`，`depth_factor: 1000`）、`data_config/dataset/tum_rgbd.yaml`。

## 7. Embodied Harness（EEH）代码现状

- 五层结构：决策 Agent、狗-臂协调、全局路线/SCAN-Planner/机械臂规划、反馈控制、传感器/执行器接口；另有**独立持久化空间记忆 Agent**（SQLite `SpatialStore`）。
- 空间记忆表：`maps`、`anchors`、`observations`、`places`、`connections`、`entities`、`relations`、`visits`、`updates`（语义更新引用观测 ID；地点/实体有稳定 ID 与 aliases；位置与语义时间分开；`measurement` vs `observation` role）；文档 `docs/spatial-memory.md`。
- 感知：`perception/` 下 `yoloe_client.py`/`yoloe_candidates.py`、`groundingdino_client.py`、`sam2_client.py`/`sam2_image_service.py`/`sam2_persistent_client.py`、`dino_features.py`（DINOv3 ViT-S/16）、`rgbd_perception.py`、`perception_frontend*.py` 等；`docs/optional-models.md`：SAM2 必需，DINOv3/YOLOE/GraspNet 可选（后两者权重未装）。
- 导航：FAST-LIO2 + SCAN-Planner（`navigation/`、`scripts/`、ROS 服务）；探索候选（LiDAR frontiers + 未拍照方向）；技能流程 `inspect_memory → navigate_place → observe_object`。
- 模型/环境：`models/sam2.1-tiny`、`models/groundingdino` 已装；`envs/vision`、`envs/dogarm`；`config/optional-models/*.json` 保存权重来源与哈希。

## 8. dimos 代码现状

- `/media/yzc/E/dimos`：Dimensional OS 仓库（Rust + Python），`dimos/perception/detection/detectors/{yoloe,grounding_dino}.py`、`dimos/models/embedding/{siglip,siglip2}.py`、`dimos/models/segmentation/yoloe.py` 等现代感知模块；未被当前 as2_mind/follow 工程引用。

---

# 需求：机器人「走一圈，自动记住见过什么、在哪」

## 目标

在现有机器狗（Unitree As2 + PiPER X）和 Agent（as2_mind）上增加一个能力：**机器人走一圈后，不用逐个物品下“看看并记住”的指令，就能自动记住沿途看到的物品、属性和位置**；之后可以用自然语言问“绿色瓶子在哪 / 走廊里有什么 / 刚才一圈看到了什么”，并能导航到对应物体附近。先在 MuJoCo 仿真跑通，最终上真狗（ROS 2）。

## 现状（简）

- 平台：As2 四足 + PiPER X 臂，头部 D455 RGB-D，腕部 D435i；仿真在 MuJoCo（真实重建的一层 SLAM 地图 + 五楼），真狗走 ROS 2。
- Agent：as2_mind（双系统 + RUA 视觉闭环），已有本地 SQLite 记忆（物品/人物/任务/偏好/背篮等）并会注入提示词，已有 `remember_visual_object`、`query_memory`、`navigate_to`、`run_visual_skill` 等工具。
- 缺口：目前物品记忆只能在任务里逐个显式“看+记”才会写入；**普通导航/伴随/走一圈不会自动记录沿途物体**，“看茶几上所有物品”这类任务也常因步数不够失败；名称靠固定别名表，没有属性描述、没有“一圈看到什么”的汇总、多视角去重/物体移动更新也没有系统处理。
- 可参考（不强制）：DualMap（两级动态物体地图+语言查询+导航，源码在 `/media/yzc/E/DualMap`）、EEH（`/media/yzc/F/DOGcode/my/piper/EmbodiedHarness`，已有 SAM2.1-tiny、GroundingDINO、YOLOE、DINOv3、VLM 与空间记忆）；机器上也已有 YOLOE/ultralytics、SAM2.1-tiny、GroundingDINO 等环境/权重可复用。
- 资源：Ubuntu 22.04 + ROS 2 Humble，RTX 4060 Ti 8GB，磁盘较紧；方案请自行评估显存/磁盘/依赖，尽量少装新东西。

## 希望实现的功能

1. **自动巡游记忆**：用户说“走一圈 / 去客厅→走廊→电梯口转一圈并记住看到的东西”（或给定巡游路线）时，机器人自动在停靠点/关键帧采集头部 RGB-D + 位姿；手动走一圈（伴随/WASD/手动导航）也能记录。不用逐物品下指令，不打断导航、伴随、急停和对话；结束后简短汇报去了哪、看到什么。
2. **发现与定位**：开放词表发现并分割物体（至少覆盖：green_bottle、blue_cup、red_hot_cup、yellow_banana、medicine_box、soup_can、f5_medicine_bottle、f5_glasses_box、f5_banana，以及桌/门/电梯等家具结构），给出世界坐标/包围盒、置信度、证据图。多视角同一物体合并去重，同色不同物体不误合，物体被挪动后再看到能更新位置。
3. **记忆内容**：名称/类别、属性（颜色/材质/状态/描述等）、位置、楼层、房间/区域、首末观测时间、证据、观测次数；跨会话、跨楼层持久化，可增量更新，不丢旧证据；不编造没测到的坐标，低置信不覆盖高置信。
4. **查询与 Agent 使用**：支持“绿色瓶子在哪 / 蓝色杯子在哪 / 走廊里有什么 / 刚才一圈看到了什么 / 离我最近的药盒 / 桌上那个装饮料的瓶子”这类查询，回答来自记忆，查不到如实说；支持名称/别名/属性/语义相似和按距离/楼层排序；记忆进入提示词。说“去绿色瓶子那里”能导航到物体附近可行走/观察位置（不撞桌、不压物体），到达后能看到目标。
5. **兼容**：不破坏现有伴随、导航（含电梯/跨层/急停）、抓放/推/背篮/视觉问答、Web 面板和测试基线；仿真与真狗共用一套核心逻辑，只做数据源适配。

## 怎么算成功（简单）

- 在真实 floor1 仿真地图走一圈后，记忆里至少有客厅的绿瓶/蓝杯/红杯/香蕉和南厅的药盒/罐头，每物一条、不重复，位置误差约 ≤0.5m；没有幻觉物体。
- 能回答“绿色瓶子在哪 / 一圈看到什么 / 离我最近的药盒”；说“去绿色瓶子那里”能到达并看到它。
- 重启 Agent 后记忆还在；再次经过不重复；物体挪动后再走一圈位置会更新，历史证据保留。
- 没有 VLM/网络时仍能完成基本检测→定位→记忆（可降级但不崩、不写假坐标）。

## 希望你（方案设计 AI）给出

1. 总体架构与数据流：采集 → 感知/3D 定位/去重 → 记忆 → 查询/LLM 集成 → 导航。
2. 技术选型与理由（模型、库、版本、许可证、显存/延迟预算、离线降级；可选路线对比：改造 DualMap / 复用 EEH 现代感知 / 新写 tour-memory 模块）。
3. 记忆 schema 与和现有 `memory.sqlite` 的兼容/迁移。
4. 巡游策略（停靠点、采集触发、视角、重访更新、何时用 VLM）。
5. Agent 集成（工具、提示词、查询与导航）。
6. 实施里程碑、测试/验收方法、风险与回滚。
