# as2_mind / follow_ant / as2_nav 常用命令与使用方法（2026-12-19 收尾版）

> 本文件汇总本地离线验证、MuJoCo 手动/自动仿真、Live 压测、标定核对以及真狗同步上机的入口命令。
> 真狗同步细节与注意事项仍以 [`HARDWARE_SYNC_CHECKLIST.md`](HARDWARE_SYNC_CHECKLIST.md) 为准。

---

## 0. 环境与目录

| 项目 | 路径 / 说明 |
|---|---|
| 主仓库（RUA + 仿真） | `/home/yzc/as2_mind/`，虚拟环境 `/home/yzc/as2_mind/.venv/bin/python` |
| 隐形狗绳底层 | `/media/yzc/F/DOGcode/my/follow/follow_ant/`（Python 3.8 兼容） |
| 导航栈 / HMI | `/home/yzc/as2_ros2_ws_backup/`（`as2_nav/`、`src/`，含 `PCT-SCAN-ROS2` 零修改） |
| 模型密钥 | `/home/yzc/as2_mind/config/secrets.env`（`DEEPSEEK_API_KEY`、`QWEN_MAAS_API_KEY` 等；切勿打印/外传） |
| 默认端口 | HMI ws `:8080`、Web 面板 `:8088`、follow_service `:8090`、Arm/NPC HTTP `:8091` |

通用前置（很多测试受宿主机代理环境变量影响）：

```bash
unset PYTHONPATH AMENT_PREFIX_PATH
export MUJOCO_GL=egl                 # 无显示环境跑 MuJoCo 渲染需要
```

---

## 1. 一键回归验证（每次改动后建议全跑一遍）

```bash
unset PYTHONPATH AMENT_PREFIX_PATH

# (a) as2_mind 离线单测：challenger(19) + core(50) + stroll_supervisor(12)  => 81 passed
cd /home/yzc/as2_mind
MUJOCO_GL=egl .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_challenger_regressions.py tests/test_core_unit.py tests/test_stroll_supervisor.py

# (b) Upgrade-A 标定/模型 40 项逐项核对（0 失败）
MUJOCO_GL=egl .venv/bin/python scripts/verify_calibration_parity.py

# (c) 7 个 MuJoCo 主动伴随闭环场景（真实 follow_ant 控制器，约 80s）=> 7 passed
MUJOCO_GL=egl .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_stroll_6_scenarios.py

# (d) follow_ant 全部离线单测 => 109 passed
cd /media/yzc/F/DOGcode/my/follow/follow_ant
/home/yzc/as2_mind/.venv/bin/python -m pytest -q -p no:cacheprovider tests/

# (e) as2_nav 工具 + HMI 测试 => 71 passed（两个目录分进程跑，或按 nav_tools→hmi 顺序合并）
cd /home/yzc/as2_ros2_ws_backup
/home/yzc/as2_mind/.venv/bin/python -m pytest -q -p no:cacheprovider src/as2_nav_tools/test src/as2_hmi/test

# (f) Live 多轮压测（真实 deepseek-flash + 隔离 sim，需云端网络，约 5~7 分钟）=> 5 passed
cd /home/yzc/as2_mind
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_live_multiturn_stress.py -m live
```

- 只跑压测某一类：把 `-m live` 换成 `-k cat3`（cat1 多轮对话/taboo、cat2 视觉语音归属、cat3 推瓶+抓香蕉入篮+取回、cat4 跨楼层导航/急停/伴随、cat5 边界并发/持久化）。
- 压测使用临时空闲端口与独立 `/dev/shm/as2_stress_*`，**不会**干扰正在运行的默认端口伴随栈。
- 压测和场景测试都会调用云端模型；若 `429`/超时，先确认网络与 `config/secrets.env` 配额。
- **Live 压测带随机性**：在线大模型偶尔会中途停下只回复不继续调工具、或把目标点测到邻近物体上；这类失败与代码无关。确定性门禁是 (a)~(e)。2026-12-19 实测记录：全量跑 cat1/cat2/cat4/cat5 通过；cat3 在修复后单独通过一次（137s），其余几次受模型行为波动影响未完成（模型停在半途 / 测错目标），非代码回归。

---

## 2. 手动仿真测试（MuJoCo 伴随栈 + Agent 对话）

> 如果之前启动过旧栈（默认端口 8080/8088/8090/8091 仍被占用），先停止：
> `scripts/start_stroll_stack.sh stop`

### 终端 A：启动仿真栈（后台，约 5~10 秒就绪）

```bash
cd /home/yzc/as2_mind
scripts/start_stroll_stack.sh                 # 默认 floor1_hybrid = 真实重建的一层 SLAM 地图（客厅+主走廊+电梯厅）
# 也可指定场景：floor1_hybrid | corridor（专用走廊+T岔口）| doorway（专用窄门）| glass_barrier（专用玻璃门）
```

- 实时画面：<http://127.0.0.1:8088/>（追尾视角 / 头部相机 / 2D 地图）
  - 页面同时有 **Owner First-Person View**（主人第一视角，用于 WASD 操控时看主人前方）与 **2D SLAM Map**（真实 floor1 地图 + 机器人/主人/航点标记）。
- 启动时会冻结默认自动巡逻：主人位置由 Web 面板 WASD 或 `owner_ctl.sh` 控制。
- 日志：`data/stroll_run/{sim,vision,follow}.log`
- 停止：`scripts/start_stroll_stack.sh stop`

### 终端 B：启动 Agent 手动对话

```bash
cd /home/yzc/as2_mind
scripts/start_mind.sh
```

进入 `as2>` 后：

```
/stroll start      # 开启伴随模式（伴随决策交给 Agent：岔口 / 玻璃门 / 真假主人判断会调快视觉模型）
/stroll status     # 查看伴随状态
/stroll stop       # 关闭伴随模式
/status            # 机器人状态
/quit              # 退出
```

伴随时可直接打字对话，例如：“往前走”“停一下”“带我去桌面”“把香蕉放进背篮”。

### 终端 C：控制主人和路人

**方式 1：Web 面板键盘控制（推荐）**

打开 <http://127.0.0.1:8088/>，点一下页面使其获得焦点，然后：

| 按键 | 动作 |
|---|---|
| `W` / `S` | 主人沿当前朝向前进 / 后退（后退会转身走向目标点） |
| `A` / `D` | 主人左转 / 右转（原地转向；配合 W 可转弯） |
| `空格` | 主人停下 |
| `R` | 主人回到页面打开时的起始位置与朝向 |
| `1` / `2` / `3` / `4` | 手势：指左 / 指右 / 低头看手机 / 站立 idle |

页面顶部会实时显示主人坐标与朝向。真一层地图（`floor1_hybrid`）初始化后主人起点在 (-1.5, -0.6)。

**方式 2：`owner_ctl.sh`（终端/脚本）**

```bash
cd /home/yzc/as2_mind
scripts/owner_ctl.sh walk 8 0                  # 主人从当前位置走向 (8, 0)，第 4 参数为速度（默认 0.45 m/s）
scripts/owner_ctl.sh gesture pointing_left     # 主人抬手指左（另有 pointing_right / pointing_forward / looking_down_phone / idle）
scripts/owner_ctl.sh gesture looking_down_phone
scripts/owner_ctl.sh gesture idle
scripts/owner_ctl.sh pose 3 0 180              # 瞬移主人到 (3, 0)，朝向 180°（第 5 参数可带 gesture）
scripts/owner_ctl.sh crowd 4 1                 # 放一个路人到 (4, 1)
scripts/owner_ctl.sh rua                       # 查看 /follow/rua/state（状态机、绳长、候选行人等）
scripts/owner_ctl.sh start | stop              # 启动/停止 follow（对应 /follow/start、/follow/stop）
```

### 建议的 4 步手测顺序

1. 终端 A 起栈（默认真实一层地图 `floor1_hybrid`），终端 B 输入 `/stroll start`，在 Web 面板按住 `W` 往前走（或用 `owner_ctl.sh walk 2.2 -10.5` 走向一楼走廊中段）：看狗是否在主人斜前方领路。
2. 走到一半按 `3`（或 `owner_ctl.sh gesture looking_down_phone`）：狗应停下回头等待，不误触发领跑。
3. 按 `1`（或 `owner_ctl.sh gesture pointing_left`）：在 `as2>` 中看它是否识别到指向并朝左领。
4. `owner_ctl.sh crowd 2.4 -8 1` 或 Web 上把路人生成到附近：看它是否跟随真主人、不跟路人。

注意事项：
- 首次加载 YOLOv8-Pose 需要几秒；若某一步没反应，看 `data/stroll_run/sim.log`、`vision.log`、`follow.log`。
- 云端模型调用会读取 `config/secrets.env`（`start_mind.sh` 自动加载）。
- 场景为专用测试场景（`stroll_*.xml`）；其中 `floor1_hybrid` 使用真实 floor1 场景 + 真实地图障碍。

---

## 3. 7 个 MuJoCo 伴随场景的验收产物

```bash
ls -lh /home/yzc/as2_mind/data/stroll_eval/
# scenario_1_startup_pointing_dir.mp4 / _keyframes.png / _diag.json
# scenario_2_lead_ahead_phone_hold.*
# scenario_3_tjunction_no_retrigger.*
# scenario_4_narrow_doorway_yield_pass.*
# scenario_5_crowd_adversarial_uwb.*
# scenario_6_voice_nav_handover.*
# scenario_7_lead_ahead_glass_barrier.*
xdg-open /home/yzc/as2_mind/data/stroll_eval/scenario_1_startup_pointing_dir.mp4
```

单独重跑某个场景（会覆盖其 mp4 / 关键帧 / 诊断）：

```bash
cd /home/yzc/as2_mind
MUJOCO_GL=egl .venv/bin/python -m pytest -q -s -p no:cacheprovider tests/test_stroll_6_scenarios.py -k scenario_3
```

---

## 4. 重建真实 SLAM 地图 / 仿真场景（一般无需重跑）

```bash
cd /home/yzc/as2_mind
export MUJOCO_GL=egl
# 输入：/media/yzc/E/BUILD2_20261206_150832_outputs/maps/{map_lower,map_upper}.pcd
.venv/bin/python sim/build_slam_scenes.py --all      # 生成 sim/slam_maps/floor{1,5}/* 与 floor{1,5}_scene.xml
.venv/bin/python sim/virtual_human_assets.py         # 生成 stroll_*.xml 测试场景（含 floor1_hybrid）
.venv/bin/python scripts/verify_calibration_parity.py
```

> 2026-12-21 说明：清理框已从“整间房/整条走廊”收窄为**窄通道 + 锚点区**（客厅茶几区、客厅门口通道、主人起步区、1.6 m 宽主走廊/电梯厅通道、南厅边桌区及连接通道）。
> 因此 PCD 中的真实隔墙/走廊结构/电梯井等大部分保留在 `map.png` 与 3D 墙体中（PCD 墙点被场景墙覆盖 45%→77%，且电梯厅保留可操作空间），而导航仍沿清理出的通道连通（所有航点/主人起点均在同一连通域，A* 可通）。

---

## 5. 真狗上机（机器狗开机后）

完整内容见 [`HARDWARE_SYNC_CHECKLIST.md`](HARDWARE_SYNC_CHECKLIST.md) 第二~四节，摘要：

```bash
# 1) 同步导航栈（不触碰 PCT-SCAN-ROS2 源码）
rsync -avz /home/yzc/as2_ros2_ws_backup/as2_nav/scripts/ <DOG_USER>@<DOG_IP>:/home/unitree/ros2_ws/as2_nav/scripts/
rsync -avz /home/yzc/as2_ros2_ws_backup/src/as2_nav_tools/as2_nav_tools/cmd_vel_udp.py <DOG_USER>@<DOG_IP>:/home/unitree/ros2_ws/src/as2_nav_tools/as2_nav_tools/
rsync -avz /home/yzc/as2_ros2_ws_backup/src/as2_hmi/as2_hmi/hmi_server.py <DOG_USER>@<DOG_IP>:/home/unitree/ros2_ws/src/as2_hmi/as2_hmi/
# 狗上：docker exec as2_slam ... colcon build --packages-select as2_nav_tools as2_hmi

# 2) 同步 follow_ant
rsync -avz --exclude '__pycache__' --exclude '.pytest_cache' \
  /media/yzc/F/DOGcode/my/follow/follow_ant/as2_follow_host/ <DOG_USER>@<DOG_IP>:/home/unitree/as2_follow/as2_follow_host/

# 3) 同步 as2_mind（排除 .venv / 缓存 / secrets.env / 本地数据）
rsync -avz --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
  --exclude 'config/secrets.env' --exclude 'data/captures/*' --exclude 'data/traces/*' \
  --exclude 'data/stroll_eval/*' --exclude 'data/e2e_evidence/*' \
  /home/yzc/as2_mind/as2_mind/ <DOG_USER>@<DOG_IP>:/home/unitree/as2_mind/as2_mind/
rsync -avz /home/yzc/as2_mind/config/calibration.json /home/yzc/as2_mind/config/mind_config.yaml \
  <DOG_USER>@<DOG_IP>:/home/unitree/as2_mind/config/
# 可选：把验收脚本一起同步（真狗上核对标定/模型）
rsync -avz /home/yzc/as2_mind/sim/calibration_parity.py <DOG_USER>@<DOG_IP>:/home/unitree/as2_mind/sim/
rsync -avz /home/yzc/as2_mind/scripts/verify_calibration_parity.py <DOG_USER>@<DOG_IP>:/home/unitree/as2_mind/scripts/
```

上机后按清单第四节逐级验证：`start_sport_bridge.sh` → `start_nav.sh` → `start_follow.sh --dry-run` → `/follow/rua/state` → `FOLLOW↔NAV` 租约 → `python3 -m as2_mind.main --floor floor1 --voice`（或 CLI 输入 `/stroll start`）。

注意：
- 真狗需要自己的 `config/secrets.env`（`chmod 600`，不要把本机密钥明文贴进聊天/文档）。
- `as2_slam` 容器需挂载 `/tmp:/tmp`（租约文件 `/tmp/as2_motion_lease.json` 靠它共享）。
- `follow_ant` 需 Python 3.8 语法兼容；Jetson 建议先导出 `yolov8n_pose_fp16.engine`（清单 Step 2 有命令）。

---

## 6. GitHub 备份（私有仓库 `unitree_dog`）

当前备份仓库：`/home/yzc/as2_ros2_ws_backup` ↔ `git@github.com:yaochenseu/unitree_dog.git`（**已设为私有**）。
仓库内布局：`as2_nav/`、`src/`、`as2_mind/`、`follow_ant/`（`as2_mind` 含 `.venv` 与 `secrets.env` 的全量备份按你要求保存；请勿改回公开）。

以后更新备份：

```bash
# 1) 同步变化到备份仓库工作区
rsync -a --delete --exclude='.git' /home/yzc/as2_mind/ /home/yzc/as2_ros2_ws_backup/as2_mind/
rsync -a --delete --exclude='.git' /media/yzc/F/DOGcode/my/follow/follow_ant/ /home/yzc/as2_ros2_ws_backup/follow_ant/
# as2_nav/src 直接在 /home/yzc/as2_ros2_ws_backup 下修改即可

# 2) 提交并推送
cd /home/yzc/as2_ros2_ws_backup
git add -A
git commit -m "backup: 2026-12-19 修复与验收更新"
git push origin main
```

> 注意：`rsync --delete` 会删除备份仓库里目标目录的多余文件（不会动 `.git` 与仓库根的其他目录）。如果不想删旧文件，去掉 `--delete`。

---

## 7. 本轮完成状态（2026-12-19）

- 已修复：租约 `seq` 解析崩溃（as2_mind / follow_ant / as2_nav HMI 三处）、`track_id` 空/NaN bbox 崩溃、真实 SLAM 地图未重建（Ground-First，floor1/floor5 已重建）、香蕉碰撞体缺 hull、`pick_at_3d` 吸附、篮内取回姿态选择与 pick 式回退、背篮账本与 `pick_at_3d` 实物一致性、异常 `NO_PROXY` 下 httpx 初始化崩溃。
- 验收结果：as2_mind 离线 81 passed；Upgrade-A 标定/模型 40/40；7 个 MuJoCo 伴随场景 7 passed；follow_ant 109 passed；as2_nav/HMI 71 passed；Live 压测 cat1/cat2/cat4/cat5 通过、cat3 修复后单独通过一次（在线模型行为波动见第 1 节说明）。
- 尚未进行（按约定等机器狗开机）：真狗文件同步与上机验证、手动交互实测（第 2 节流程）。
