# 系统架构

## 节点与话题

```
机器人 eth10（原生 DDS）
  rt/utlidar/cloud_livox_mid360   雷达点云 10 Hz
  rt/utlidar/imu_livox_mid360     雷达 IMU 200 Hz
  rt/api/sport/request|response   运动指令/应答
        │
        ▼（Docker as2_slam，host 网络）
┌─────────────────────────────────────────────────────────────┐
│ super_lio relocation_node                                   │
│   ├─ /lio/odom          imu 系位姿                          │
│   ├─ /lio/cloud_world   世界系点云                          │
│   └─ /pct_path（由 pct_planner 发布）                       │
│ as2_pose_relay                                              │
│   └─ /body_pose         world → base_link（外参在节点内）   │
│ pct_planner（PCT 全局规划，静态 tomogram）                  │
│   └─ /pct_path                                              │
│ pct_path_relay                                              │
│   └─ /initial_path（transient_local）                       │
│ scan_planner_node（SCAN 局部，navi_mode 3）                 │
│   ├─ 订阅 /lio/odom /lio/cloud_world /initial_path          │
│   └─ 发布局部轨迹                                           │
│ closed_loop_controller                                      │
│   └─ /cmd_vel                                               │
│ cmd_vel_udp（限速、急停、对准通道优先级）                   │
│   └─ UDP 127.0.0.1:9998                                     │
│ as2_hmi（Web HMI，:8080）                                   │
│   ├─ 订阅 /body_pose /lio/cloud_world /pct_path             │
│   └─ 发布 /initialpose /goal_pose /estop /speed_limit       │
│           /align_enable /align_cmd_vel                      │
└─────────────────────────────────────────────────────────────┘
        │
        ▼（宿主机）
sport_raw_bridge：UDP → 原生 DDS rt/api/sport/request
  api_id=1008（Move），参数 {"x":vx,"y":vy,"z":wz}
  20 Hz；0.5 s 无指令归零；限幅 1.0/0.5/1.0；/estop 立即零速
```

## 坐标系

- `world`：地图坐标系（等同建图起点系，`map→world` 为 identity）；
- `base_link`：机身坐标系；
- `hesai_lidar`：雷达坐标系（外参已知，实测矩阵）；
- Super-LIO 输出 `imu` 系位姿，pose relay 用外参转成 `base_link`。

## 导航流程（HMI）

```
设目标（可带 0–360° 朝向）
  → 点“开始导航”
  → HMI 发布 /initialpose（当前位姿）+ /goal_pose（目标）
  → PCT 规划 → /pct_path → /initial_path
  → SCAN 局部规划 + 控制器 → /cmd_vel
  → cmd_vel_udp → 桥 → 机器人
  → 到点 <0.25 m
  → 若设了朝向：HMI 对准循环（/align_enable 抢占 /cmd_vel，容差 3°、超时 6 s）
  → 结束
```

## 安全机制

| 机制 | 位置 | 行为 |
|---|---|---|
| `/estop` | HMI → cmd_vel_udp | 立即发零速并锁存 |
| 指令超时 | cmd_vel_udp | 0.5 s 无 /cmd_vel 归零 |
| 桥超时 | sport_raw_bridge | 0.5 s 无 UDP 归零 |
| 桥限幅 | sport_raw_bridge | vx ±1.0, vy ±0.5, wz ±1.0 |
| 速度上限 | cmd_vel_udp | 0.1–1.0 m/s（HMI 目前限 0.5） |
| SCAN 失败保护 | scan_planner | 连续失败 → 紧急停止 |

## HMI WebSocket 协议

服务端每 100 ms 推送：

```json
{"type":"state","pose":{...},"points":[...],"path":[[x,y],...],
 "goal":{...},"status":"IDLE|READY|PLANNING|MOVING|ALIGNING|ARRIVED|ESTOP",
 "dist":1.23,"speed":0.5,"estop":false,"cloud":[[x,y],...]}
```

客户端命令：`goal` / `start` / `stop` / `resume` / `clear` / `speed` /
`save_point` / `delete_point`。
