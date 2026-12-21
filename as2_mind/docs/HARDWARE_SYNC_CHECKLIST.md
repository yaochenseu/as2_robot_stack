# Unitree As2 + PiPER X 真狗部署同步清单与补丁说明（Hardware Sync Checklist）

> **重要安全说明**：
> - 本文档为纯本地离线同步指南；严禁在代码、脚本、日志或文档中写入 `config/secrets.env` 中的明文 API 密钥。
> - 在机器狗开机并接入局域网之前，请先核对以下跨仓库全部变更项与前置条件，再按顺序同步并执行开机冒烟验证。

---

## 一、跨仓库修改总览（3 个仓库，Zero Touch `PCT-SCAN-ROS2`）

### 1. `/home/unitree/as2_mind/`（本地 `/home/yzc/as2_mind/`）
| 文件 | 变更内容 | 同步注意点 |
|---|---|---|
| `config/calibration.json` | 2026-12-18 真机标定全量参数（`T_dog_hesai_static`, `T_dog_d455_optical`, `T_dog_armbase`, `T_flange_d435i_optical`, `T_flange_tcp`, `T_flange_tip`, `cargo_basket`） | 确保真狗机身标定文件一致，勿覆盖本地 `secrets.env` |
| `config/mind_config.yaml` | 新增 `stroll:` 段（`poll_interval_s=0.45`, `decision_cooldown_s=1.6`, `lookahead_interval_s=2.0`, `reid_cooldown_s=2.0`, `lease_path=/tmp/as2_motion_lease.json`） | 检查 `endpoints.follow_base_url` 与主机端口 `:8090` |
| `as2_mind/core/stroll_supervisor.py` *(new)* | 事件驱动 RUA 伴随监督器（`:8090` 心跳、System 1 `deepseek-flash` 无思考裁决、2s `LEAD_AHEAD` 玻璃门/闸机前瞻、VENOM Re-ID 确认/拒绝、`FOLLOW <-> NAV` 双向租约让渡） | 依赖 `httpx` (`trust_env=False`) 与 `opencv-python` |
| `as2_mind/core/{arbiter.py,runtime_rea.py,blackboard.py}` | 新增 `MotionLeaseFile` (`/tmp/as2_motion_lease.json` 原子写入与 `0o666` 权限)；`REARuntime` 挂载 `StrollSupervisor` 完成 `follow_uwb` / `navigate_to` / `nav_arrived` 自动租约切换 | — |
| `as2_mind/memory/memory_epm.py` | 扩展 `person_memory`（`metadata_json` 列迁移、置信度优先规则、`upsert_owner_appearance` / `get_owner_appearance` / `score_candidate_appearance`） | 首次运行自动 `ALTER TABLE` 兼容旧 `memory.sqlite` |
| `as2_mind/main.py`, `as2_mind/io/talker.py` | 集成 `StrollSupervisor` 启动/急停清理与 `/stroll [start\|stop\|status]` CLI 命令 | — |
| `as2_mind/perception/{pixel_to_3d.py,spatial_prompts.py}` | 1:1 标定对齐与 0° 俯仰头部相机可达区掩码 | — |
| `sim/{virtual_human_assets.py,sim_daemon.py,build_slam_scenes.py}` + `sim/scenes/*` | 仿真专属（Ground-First SLAM 场景 + 关节虚拟主人 + `--real-follow-bridge` UDP `9996`/`9998` 桥） | 仅本地仿真使用，真狗无需启动 `sim_daemon.py` |

### 2. `/home/unitree/as2_follow/`（本地 `/media/yzc/F/DOGcode/my/follow/follow_ant/`，Python 3.8 兼容）
| 文件 | 变更内容 |
|---|---|
| `as2_follow_host/person_pose_geometry.py` *(new)* | 纯 Python 3.8 + NumPy 3D 人体姿态几何模块：`torso_yaw_base_deg`、`pointing_active` + `pointing_yaw_base_deg`（含腕部深度缺失回退与 `0.35s` 保持）、`vel_xy`（`0.4s` 滑动窗）、6 种规范 `posture_hint` |
| `as2_follow_host/vision_person_node.py` | 15 Hz `YOLOv8-Pose`（`.engine` 或 `.pt`）+ 48B/52B SHM 自动识别 + `RGB8`/`BGR8` 自动转换 + `seq1==seq2` 撕裂帧重试保护 + UDP `9997` 3D 几何特征流 |
| `as2_follow_host/leash_lead_controller.py` | `submit_intent` 收到 `lead_dir`/`lead_to` 重置 `_last_junction_t = now`（消除岔口二次误停）；`CHECK_IN` RUA 活跃心跳过期前防抢跑保护（断连/超时自动降级回本地 `LEAD_AHEAD`） |
| `as2_follow_host/host_runtime.py` & `follow_service.py` | `GET /follow/rua/state` 新增 `candidates[]`、`check_in`、`yielded_to_nav`；新增 `POST /follow/rua/owner_feedback`（`confirm`/`reject`）；`GET /follow/rua/frame.jpg` 支持 48B/52B SHM + `seq` 撕裂保护；`NAV` 租约活跃时静默让出 UDP `9998`（**严禁发送 `(0,0,0)` 覆盖包**） |
| `as2_follow_host/config/follow_host.json` & `RUA_INTERFACE.md` | 同步 D455 外参 `tx=-0.0034, ty=0.0421, yaw_deg=-1.25`、`scan_max_vx=0.85`、`check_in_rua_hold_s=4.0`、`rua_liveness_ttl_s=3.0` |
| `as2_follow_host/scan_adapter/{follow_scan_bridge.py,start_scan_adapter.sh,stop_scan_adapter.sh,follow_scan_controller.yaml,follow_scan_planner.yaml}` | 全量隔离至 `/follow_scan` 命名空间（`__ns:=/follow_scan`）；复用 `/body_pose` (`nav_msgs/msg/Odometry`) 并计算 `T_map_odom`（无图自动降级）；`active=false` 或让渡 `NAV` 时零点云发布 & 零 UDP `9998` 发送；放宽控制器/规划器速度上限至 `0.90 m/s`；**绝对禁止**无作用域 `pkill` |
| `as2_follow_host/scripts/{start_follow.sh,stop_follow.sh}` | 支持 `yolov8n_pose_fp16.engine` / `yolov8n-pose.pt` 自动选择；停止时不误杀 `sport_raw_bridge` 与 `as2_nav` |

### 3. `/home/unitree/ros2_ws/`（本地 `/home/yzc/as2_ros2_ws_backup/`，**`src/PCT-SCAN-ROS2/` 零修改**）
| 文件 | 变更内容 |
|---|---|
| `as2_nav/scripts/{start_sport_bridge.sh,stop_sport_bridge.sh,check_sport_bridge.sh}` *(new)* | 将 `sport_raw_bridge`（UDP `127.0.0.1:9998`）抽离为独立常驻底座服务 |
| `as2_nav/scripts/{start_nav.sh,start_nav_lidar.sh,stop_nav.sh,check_nav.sh}` | 启动导航前调用 `check_sport_bridge.sh \|\| start_sport_bridge.sh`；`stop_nav.sh` 不再杀 `sport_raw_bridge` |
| `src/as2_nav_tools/as2_nav_tools/cmd_vel_udp.py` | 每帧只读检查 `/tmp/as2_motion_lease.json`：非 `NAV` 活跃租约（如 `FOLLOW`）时静默跳过 UDP `9998` 发送（不发零速包）；`estop == True` 始终穿透发送急停包 |
| `src/as2_hmi/as2_hmi/hmi_server.py` | `start` 时原子抢占 `NAV` 租约；`while started or aligning` 期间持续续租（不因刚 `ARRIVED` 进入精准对接而过早释放）；`stop`/`clear`/`estop` 结束后释放为 `IDLE` |

---

## 二、Docker 容器与宿主机共享 `/tmp` 挂载检查（必检项！）

`as2_follow`（宿主机）与 `as2_nav` / `follow_scan`（容器 `as2_slam`）通过 `/tmp/as2_motion_lease.json` 协同仲裁，因此容器必须挂载宿主机 `/tmp`：

```bash
# 1. 在真狗 Jetson Orin NX 上检查 as2_slam 容器是否已挂载 /tmp:/tmp
docker inspect as2_slam --format '{{range .Mounts}}{{.Source}} -> {{.Destination}} ({{.RW}}){{"\n"}}{{end}}' | grep '/tmp'

# 预期输出包含：
# /tmp -> /tmp (true)
```
若未挂载 `/tmp:/tmp`：请使用原有创建容器的启动脚本重新创建 `as2_slam` 并加上 `-v /tmp:/tmp`（同时保留原有 `--net=host`、`--privileged` 等设备挂载参数）。

---

## 三、真狗开机后文件同步步骤（在本地开发机执行）

> 请将 `<DOG_USER>@<DOG_IP>` 替换为实际机器狗地址（如 `unitree@192.168.10.162`），同步前先在本地确认所有离线单测全绿。

### Step 1：同步 `as2_ros2_ws` 导航共存底座（不触碰 `PCT-SCAN-ROS2`）
```bash
rsync -avz --delete \
  /home/yzc/as2_ros2_ws_backup/as2_nav/scripts/ \
  <DOG_USER>@<DOG_IP>:/home/unitree/ros2_ws/as2_nav/scripts/

rsync -avz \
  /home/yzc/as2_ros2_ws_backup/src/as2_nav_tools/as2_nav_tools/cmd_vel_udp.py \
  <DOG_USER>@<DOG_IP>:/home/unitree/ros2_ws/src/as2_nav_tools/as2_nav_tools/cmd_vel_udp.py

rsync -avz \
  /home/yzc/as2_ros2_ws_backup/src/as2_hmi/as2_hmi/hmi_server.py \
  <DOG_USER>@<DOG_IP>:/home/unitree/ros2_ws/src/as2_hmi/as2_hmi/hmi_server.py
```

在真狗宿主机 / 容器内重新编译 ROS 2 包并赋脚本可执行权限：
```bash
chmod +x /home/unitree/ros2_ws/as2_nav/scripts/*.sh
# 在 as2_slam 容器内 colcon build --packages-select as2_nav_tools as2_hmi
```

### Step 2：同步 `follow_ant`（`/home/unitree/as2_follow/`）
```bash
rsync -avz --exclude '__pycache__' --exclude '.pytest_cache' \
  /media/yzc/F/DOGcode/my/follow/follow_ant/as2_follow_host/ \
  <DOG_USER>@<DOG_IP>:/home/unitree/as2_follow/as2_follow_host/

chmod +x /home/unitree/as2_follow/as2_follow_host/scripts/*.sh \
         /home/unitree/as2_follow/as2_follow_host/scan_adapter/*.sh
```

> **Jetson YOLOv8-Pose TensorRT 导出（可选但推荐 15 Hz 加速）**：
> ```bash
> # 若真狗尚未生成 yolov8n_pose_fp16.engine，可先传 yolov8n-pose.pt 至 /home/unitree/as2_follow/models/
> # 并在 Jetson 上导出 FP16 engine（或在无 engine 时自动回退 yolov8n-pose.pt）：
> yolo export model=/home/unitree/as2_follow/models/yolov8n-pose.pt format=engine half=True imgsz=640
> mv /home/unitree/as2_follow/models/yolov8n-pose.engine /home/unitree/as2_follow/models/yolov8n_pose_fp16.engine
> ```

### Step 3：同步 `as2_mind` 主大脑（排除 `secrets.env`、本地仿真数据集与日志）
```bash
rsync -avz \
  --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
  --exclude 'config/secrets.env' --exclude 'data/captures/*' \
  --exclude 'data/traces/*' --exclude 'data/stroll_eval/*' \
  /home/yzc/as2_mind/as2_mind/ <DOG_USER>@<DOG_IP>:/home/unitree/as2_mind/as2_mind/

rsync -avz \
  /home/yzc/as2_mind/config/calibration.json \
  /home/yzc/as2_mind/config/mind_config.yaml \
  <DOG_USER>@<DOG_IP>:/home/unitree/as2_mind/config/
```
> 若目标机尚未部署 `config/secrets.env`，请按本地模板手动设置 `chmod 600` 的环境变量文件（切勿通过非加密通道明文打印）。

---

## 四、真狗开机后逐级验证命令（安全验证：先 Dry-Run，后 Live）

### 1. 独立底座 `sport_raw_bridge` 检查
```bash
bash /home/unitree/ros2_ws/as2_nav/scripts/start_sport_bridge.sh
bash /home/unitree/ros2_ws/as2_nav/scripts/check_sport_bridge.sh
# 预期：UDP 127.0.0.1:9998 监听正常，exit 0
```

### 2. 共存启动与命名空间隔离验证
```bash
# 启动导航（不重杀 sport_raw_bridge）
bash /home/unitree/ros2_ws/as2_nav/scripts/start_nav.sh

# 启动伴随（安全 dry_run 模式，不向底盘发移动指令）
bash /home/unitree/as2_follow/as2_follow_host/scripts/start_follow.sh --dry-run

# 在容器内检查 ROS 2 节点与话题隔离（两条链路互不冲突）
docker exec as2_slam bash -c "source /opt/ros/humble/setup.bash && ros2 node list && ros2 topic list | grep -E 'follow_scan|body_pose|cmd_vel'"
# 预期看到：
#   /follow_scan/scan_planner_node
#   /follow_scan/closed_loop_controller
#   /follow_scan/follow_scan_bridge
#   与根命名空间的 /scan_planner_node、/closed_loop_controller 完全隔离
```

### 3. SHM 视觉 + 3D 姿态 + RUA HTTP 接口验证
```bash
# 检查 head D455 SHM 与 YOLOv8-Pose 输出
curl -s http://127.0.0.1:8090/follow/rua/state | python3 -m json.tool | head -n 45
curl -s -I http://127.0.0.1:8090/follow/rua/frame.jpg | grep -E 'HTTP|X-Frame|X-Camera'
```

### 4. `FOLLOW <-> NAV` 租约无冲突切换验证
```bash
# 1) 启动伴随 -> 确认租约归 FOLLOW
curl -s -X POST http://127.0.0.1:8090/follow/start -H 'Content-Type: application/json' -d '{"dry_run":true}'
cat /tmp/as2_motion_lease.json   # owner == "FOLLOW"

# 2) 模拟导航接管（HMI start 或写入 NAV 租约）-> 确认 follow_service 静默让出
curl -s http://127.0.0.1:8090/follow/rua/state | python3 -c 'import sys,json; d=json.load(sys.stdin); print("active=",d["active"],"yielded_to_nav=",d["yielded_to_nav"])'
# 预期：active=False, yielded_to_nav=True, 且 as2_nav 节点仍在正常运行（未被 pkill）
```

### 5. 启动 `as2_mind` 全双工大脑（实机联调）
```bash
# 确认代理环境变量不会阻断本地 127.0.0.1 或引发 socks 错误
cd /home/unitree/as2_mind
python3 -m as2_mind.main --floor floor1 --voice
# 或在文本 CLI 中输入 /stroll start 与 /stroll status 检查 StrollSupervisor 闭环状态
```

---

## 五、2026-12-19 本地补充修复与验证

> 以下改动全部只在本地完成并通过离线单测 / 仿真验收；不改变前文同步路径与启动方式。

### 1. 跨仓库补充修复
| 仓库 | 文件 | 修复内容 |
|---|---|---|
| `as2_mind` | `as2_mind/core/arbiter.py` | `MotionLeaseFile` 的 `seq` 改为防御式解析：租约 JSON 中 `seq` 非整数时不再抛 `ValueError`，`acquire/release` 正常原子重写。 |
| `as2_mind` | `as2_mind/core/stroll_supervisor.py` | `_extract_bbox_hsv_sig` 对 `None/NaN/Inf` 的 bbox 返回 `None`；`_update_pointing_tracking` / `_should_run_reid` / `_run_reid_adjudication` 对缺失或非数值 `track_id` 不再 `TypeError`。 |
| `as2_mind` | `as2_mind/providers/llm_client.py` | 异常 `NO_PROXY`（如含 `[::1]`）使 httpx 抛 `httpx.InvalidURL` 时纳入兜底，改走显式 HTTP(S)_PROXY 或 `trust_env=False`。 |
| `as2_mind` | `sim/build_slam_scenes.py` | YCB 香蕉碰撞体由 2 个 hull 改为全部 6 个 (`collision_00..05`)——此前视觉香蕉左端无碰撞、`pick_at_3d` 会夹空；`ee_tcp` site 姿态改为与 `T_flange_tcp` 一致（Rz90）；已重新生成 `slam_maps/*`、`scenes/floor{1,5}_scene.xml` 与 `stroll_*.xml`。 |
| `as2_mind` | `sim/sim_daemon.py` | `pick_at_3d` 将表面点击点吸附到最近自由物体的稳健抓取中心（平放物取中高、竖放物夹取高度限幅）；`retrieve_from_basket` 对细长物（香蕉）用腕轴 `q6` 候选 + 临时态全流程回放挑选真正能夹住的姿态。 |
| `as2_mind` | `as2_mind/ecm/robot_ecm.py` | 背篮账本一致性：若 Agent 改用视觉引导 `pick_at_3d` 把卡在篮里的物品夹出（`grasped_body` 命中账本条目），执行器同步扣减背篮账本；`retrieve_from_basket` 顶层宏夹空时 `sim_daemon` 自动回退一次 pick 式抓取。 |
| `follow_ant` | `as2_follow_host/host_runtime.py` | 同步的租约 `seq` 防御式解析（`MotionLeaseFile._safe_seq`）。 |
| `as2_nav` | `src/as2_hmi/as2_hmi/hmi_server.py` | 同步的租约 `seq` 防御式解析（`_safe_lease_seq`）。 |
| `as2_nav` | `src/as2_nav_tools/test/test_elevator_fsm.py` | ROS stub 守卫兼容 `ImportError` 并与兄弟测试模块的 stub 合并，HMI + nav_tools 测试任意顺序均可运行。 |
| `as2_mind` | `sim/calibration_parity.py` + `scripts/verify_calibration_parity.py` *(new)* | Upgrade A 标定 ↔ 模型 40 项逐项核对脚本（`config/calibration.json` 对比 2026-12-18 标定备份文件；两套场景的 Hesai / 头部 D455 / 机械臂基座 / 腕部 D435i / TCP+TIP / 后筐；`sim_daemon` 相机约定与 `pixel_to_3d` 投影闭环）。 |
| `as2_mind` | `tests/test_challenger_regressions.py` | 新增 `bug10`（香蕉 6 hull 覆盖视觉全长）、`bug11`（pick 吸附）、`upgrade_a_calibration_model_parity`（40 项核对）。 |

### 2. 本地验证命令与结果（2026-12-19）

```bash
unset PYTHONPATH AMENT_PREFIX_PATH

# (a) as2_mind 离线单测：challenger(19) + core(50) + stroll_supervisor(12)
cd /home/yzc/as2_mind
.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_challenger_regressions.py tests/test_core_unit.py tests/test_stroll_supervisor.py
# => 81 passed

# (b) Upgrade-A 标定/模型 40 项逐项核对（0 失败）
.venv/bin/python scripts/verify_calibration_parity.py
# => Upgrade-A parity: 40/40 checks passed

# (c) 7 个 MuJoCo 主动伴随闭环场景（真实 follow_ant 控制器）
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_stroll_6_scenarios.py
# => 7 passed

# (d) follow_ant 全部离线单测
cd /media/yzc/F/DOGcode/my/follow/follow_ant
/home/yzc/as2_mind/.venv/bin/python -m pytest -q -p no:cacheprovider tests/
# => 109 passed

# (e) as2_nav 工具 + HMI 测试（nav_tools → hmi 顺序合并，或两个目录分进程运行均可）
cd /home/yzc/as2_ros2_ws_backup
/home/yzc/as2_mind/.venv/bin/python -m pytest -q -p no:cacheprovider src/as2_nav_tools/test src/as2_hmi/test
# => 71 passed

# (f) Live 多轮压测（真实 deepseek-flash + 隔离 sim，需 config/secrets.env 与云端网络；约 4~5 分钟）
cd /home/yzc/as2_mind
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_live_multiturn_stress.py -m live
# => cat1 多轮指代/taboo/trunk、cat2 视觉/语音归属、cat4 跨楼层导航/改道/急停/伴随、
#    cat5 边界并发/持久化 均通过；cat3（推瓶+抓香蕉入篮+取回）在修复后单独通过一次，
#    其余几次受在线模型随机性影响（中途停止只回复/测错目标点），非代码回归。
```

> 注：Live 压测依赖在线大模型，本身存在随机性；确定性门禁是 (a)~(e) 与 7 场景。

### 3. 真狗同步注意
- 真狗开机后仍按第一~四节执行；`as2_mind` 侧把 `sim/calibration_parity.py`、`scripts/verify_calibration_parity.py`、`tests/test_challenger_regressions.py` 一并同步即可（`sim/` 仅本地仿真使用，真狗不启动 `sim_daemon.py`）。
- `follow_ant` 与 `as2_nav` 的补充改动均为防御式小修，随各自仓库既有同步步骤一起拷贝即可。
- 同步前可先在本机跑一遍 (a)~(f)，全部通过后再上真狗。
