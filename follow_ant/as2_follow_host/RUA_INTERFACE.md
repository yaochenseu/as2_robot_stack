# Unitree As2 主动伴随 — 外部 RUA 对接接口契约

本文档定义 **机器狗本地伴随执行层 (`control_mode: "leash_lead"`)** 暴露给外部 **RUA（场景理解 / 意图决策 Agent）** 的全部 HTTP/JSON 接口。

> **核心分工**：
> - **本机（Jetson）负责**：UWB 1D 隐形狗绳测距与调速、原生无图 `SCAN-Planner` 3D 避障走路、本地原地转身对眼/停稳、安全空地投影与急停护栏。
> - **RUA 负责**：读图 + 读状态 → 理解“人想去哪（手势/朝向/停走）”与“前面什么路（走廊/门/岔口/靠边位）” → 下发一句高层意图。
> - **相机物理前提**：头部 D455 朝前安装——**领跑 (`LEAD_AHEAD`) 时看到的是前路（看不到身后主人）；停下回头 (`CHECK_IN`) 时看到的是主人（看手势、朝向与停走）**。

---

## 一、服务地址

默认监听在机器狗宿主机 `8090` 端口：
- 局域网常用：`http://192.168.0.5:8090` 或 `http://192.168.10.162:8090`
- 狗上本机：`http://127.0.0.1:8090`

前置控制接口（启停与切模式）：
- 启动伴随：`POST /follow/start` body `{"dry_run": false}`
- 停止伴随：`POST /follow/stop`
- 切换模式：`POST /follow/config` body `{"control_mode": "leash_lead"}`（可选 `"leash_lead" | "reactive" | "scan_planner"`）

---

## 二、4 个 RUA 专用接口

### 1. 读取当前伴随状态与场景摘要：`GET /follow/rua/state`

RUA 可按 **0.5 ~ 2 Hz** 轮询，当 `needs_decision == true` 时立即拍图决策（平时也可在 `LEAD_AHEAD` 中低频看前路）。

返回示例：
```json
{
  "ts": 1797600123.456,
  "active": true,
  "dry_run": false,
  "estopped": false,
  "yielded_to_nav": false,
  "control_mode": "leash_lead",
  "state": "CHECK_IN",
  "executor_owner": "host_reactive",
  "needs_decision": true,
  "decision_reason": "leash_tight",
  "active_intent_action": null,
  "check_in": {
    "active": true,
    "started_t": 1797600122.1,
    "hold_until_t": 1797600126.1,
    "rua_alive": true,
    "reason": "leash_tight"
  },
  "robot_pose": {
    "x": 2.45,
    "y": 0.12,
    "yaw_deg": 176.5,
    "vx": 0.0,
    "vy": 0.0,
    "wz": 0.0,
    "mode": 3
  },
  "leash": {
    "dist_m": 2.58,
    "rate_mps": 0.31,
    "zone": "tight",
    "scan_max_vx": 0.24,
    "uwb_valid": true
  },
  "owner": {
    "locked": true,
    "in_camera": true,
    "in_lidar": true,
    "in_base": {
      "x": 2.42,
      "y": -0.15,
      "dist_m": 2.425,
      "bearing_deg": -3.5
    }
  },
  "candidates": [
    {
      "track_id": 1,
      "bbox_xyxy": [260.0, 95.0, 380.0, 440.0],
      "conf": 0.91,
      "x_base": 2.42,
      "y_base": -0.15,
      "x_world": 2.42,
      "y_world": -0.15,
      "dist_m": 2.425,
      "bearing_deg": -3.5,
      "is_owner": true,
      "reid_score": 0.89,
      "hsv_sim": 0.89,
      "torso_yaw_base_deg": 178.0,
      "pointing_active": false,
      "pointing_yaw_base_deg": null,
      "vel_xy": [0.0, 0.0],
      "posture_hint": "looking_down"
    }
  ],
  "corridor": {
    "front_free_m": 3.8,
    "w_left_m": 1.9,
    "w_right_m": 1.6,
    "doorway_ahead": false,
    "junction_ahead": false
  },
  "camera": {
    "model": "d455",
    "active": true,
    "det_count": 1,
    "frame_url": "/follow/rua/frame.jpg"
  }
}
```

**关键字段说明**：
- `state`（4 种行为状态）：
  - `CHECK_IN`：狗已停稳、面向主人对眼（此时看图判断主人手势/朝向/停走）。
  - `LEAD_AHEAD`：狗正由 `SCAN-Planner` 向前领跑（此时看图判断前路门/岔口/靠边点）。
  - `YIELD_PASS`：狗正一口气穿过窄门/窄道。
  - `TURN_BACK_FIND`：狗正在转身或小跑找回主人。
- `needs_decision` & `decision_reason`：当狗停下对眼、绳子拉紧 (`leash_tight`)、到达 RUA 目标点 (`arrived_rua_waypoint`)、遇到岔路口 (`junction_ahead`)、过完门 (`cleared_doorway`)、或重新找回主人 (`rejoined_owner`) 时置为 `true`。
- `leash.zone`：`slack`（<1.2 m，主人紧跟）/ `comfort`（1.2–2.15 m）/ `slow`（2.15–2.55 m）/ `tight`（≥2.55 m，绳紧已停下回头）。
- `candidates`：当前视野/雷达跟踪的所有行人候选，含 `track_id`、`bbox_xyxy`、`x_base`/`y_base`、`x_world`/`y_world`、`is_owner`、`reid_score`/`hsv_sim`，以及 3D 几何特征 `torso_yaw_base_deg`、`pointing_active`、`pointing_yaw_base_deg`、`vel_xy`、`posture_hint`（`pointing_left` / `pointing_right` / `pointing_forward` / `standing_still` / `walking` / `looking_down`）。
- `check_in` & `yielded_to_nav`：记录 RUA 心跳活跃期 `CHECK_IN` 防抢跑窗口与 `NAV` 租约让出状态（`NAV` 接管时伴随侧静默让出 UDP `9998`，绝不发送零速覆盖）。

---

### 2. 拉取最新头部 D455 画面：`GET /follow/rua/frame.jpg`

- 返回 `Content-Type: image/jpeg` 的实时头相机 RGB 图像（`640×480`）。
- 响应 Header 附带相机实时内参：
  - `X-Frame-Seq`：帧序号
  - `X-Frame-Ts`：Unix 时间戳
  - `X-Camera-Intrinsics`：JSON 字符串 `{"seq", "ts", "width", "height", "fx", "fy", "cx", "cy", "depth_scale"}`
- 若头相机未启动，返回 `503` 及 JSON 错误说明。

---

### 3. 下发高层语义意图：`POST /follow/rua/intent`

坐标系约定：
- `frame: "base_link"`（**默认，强烈推荐 VLM/RUA 使用**）：以狗当前机身为准，**`+x` 朝前、`+y` 朝左、`yaw_deg > 0` 朝左转**。
- `frame: "world"`：里程计世界坐标系。

支持的 6 种 `action`：

| `action` | 典型场景（含手势/语义映射） | 必填字段 | 可选字段 |
|---|---|---|---|
| **`lead_to`** | 前方有明确领跑目标点（如大厅空地、靠边位置） | `x`, `y` | `frame` (`"base_link"`), `speed` (`0.15~0.80`), `ttl_s` (`8.0`), `intent_id` |
| **`lead_dir`** | 手势指向左/右/前，或判断主人朝向某方向要走 | `yaw_deg`, `dist_m` (`1.0~5.0`) | `frame` (`"base_link"`), `speed`, `ttl_s`, `intent_id` |
| **`yield_pass`** | 前方是窄门/窄道，指定门外宽敞落点一口气穿过 | `x`, `y` | `frame` (`"base_link"`), `speed` (`0.42`), `ttl_s` |
| **`check_in`** | 主动靠边停下、回头看主人 | 无 | `pull_side` (`"left" \| "right"`) |
| **`stop_wait`** | 主人抬手掌示意“停” / 正在原地看手机 | 无 | `ttl_s`（持续保持原地对眼静止，不触发本地起步） |
| **`turn_back_find`** | 主人招手“过来”或判断主人已拐去左侧/右侧 | 无 | `hint_side` (`"left" \| "right"`) |

**调用示例（curl）**：
```bash
# 1. 看到主人在 CHECK_IN 时手指向左前方 -> 下令往左前 45 度领跑 3.2 m
curl -s -X POST http://127.0.0.1:8090/follow/rua/intent \
  -H 'Content-Type: application/json' \
  -d '{"action":"lead_dir","yaw_deg":45,"dist_m":3.2,"frame":"base_link","speed":0.55,"ttl_s":8.0}'

# 2. 领跑中看到前方 2.5 m 是窄门 -> 下令一口气穿门到门外 3.8 m 靠右 0.3 m 处
curl -s -X POST http://127.0.0.1:8090/follow/rua/intent \
  -H 'Content-Type: application/json' \
  -d '{"action":"yield_pass","x":3.8,"y":-0.3,"frame":"base_link","speed":0.42}'

# 3. 看到主人抬手掌叫停 -> 保持停稳面对主人 6 秒
curl -s -X POST http://127.0.0.1:8090/follow/rua/intent \
  -H 'Content-Type: application/json' \
  -d '{"action":"stop_wait","ttl_s":6.0}'
```

---

### 4. 主人身份确认 / 拒绝回调：`POST /follow/rua/owner_feedback`

当场景中存在多名行人（`candidates` 列表有多个候选）或视觉 Re-ID 发生摇摆时，RUA 可结合系统记忆与视觉画面对指定 `track_id` 进行显式确认或临时拉黑：

```json
{"track_id": 1, "action": "confirm", "reason": "red_jacket_verified", "appearance_hint": {"sig": [...]}}
```
- `action: "confirm"`：将该 `track_id` 提升并锁定为真主人，刷新视觉外观模板。
- `action: "reject"`：临时抑制/拉黑该 `track_id`（默认 `reject_ttl_s: 8.0` 秒），防止伴随状态机误跟路人。

---

## 三、本地安全保障（RUA 无需操心的事）

1. **防点进墙里**：宿主机收到 `lead_to / lead_dir / yield_pass` 目标点后，自动用激光雷达距离场将其投影到 `clearance >= 0.45 m` 的安全空地，再交给原生 `SCAN-Planner` 绕障走过去。
2. **隐形狗绳硬兜底**：即使 RUA 下发了 8 秒的 `lead_to`，只要主人突然停步或拐弯导致 UWB 绳距绷紧（`≥ 2.55 m`），本地会立即刹停 `SCAN-Planner` 并切回 `CHECK_IN` 回头找人，同时将 `needs_decision` 置为 `true` 通知 RUA。
3. **RUA 断网 / 超时无感降级**：若 `ttl_s` 过期且 RUA 未下发新指令，机器狗自动切换为本地激光雷达通道领跑与对眼兜底，不会死机也不会失控。
4. **硬件急停最高优先级**：UWB 急停键（`L1` / `P`）与 `POST /follow/estop` 随时一键锁零速度。
