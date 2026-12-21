# Unitree As2 宿主机伴随部署包（`as2_follow_host`）

面向 **Unitree As2 EDU + Orin NX 宿主机（Ubuntu 20.04 / Python 3.8）** 的独立伴随运行时与 Agent Skill HTTP 服务，完全隔离在 `/home/unitree/as2_follow/`，不修改 `/home/unitree/ros2_ws/` 或 `as2_slam` 容器。

## 阶段 1 上机验证清单（开机后按序执行）

- [ ] **1. 核对并整合已有 UWB 角度卡尔曼滤波（重点记忆项）**：
  - 用户此前已在机器狗上尝试过针对 UWB 角度翻转的卡尔曼滤波方案。
  - 上机后第一时间检索狗上已有 UWB 滤波实现并对比实测表现，把更优策略整合进 `mv_follow/sensors.py` 的门控与 1D 仅测距 EKF 更新中。
- [ ] **2. 编译并验证 `sensor_bridge.cpp`**：
  - 运行 `bash /home/unitree/as2_follow/as2_follow_host/scripts/deploy_to_dog.sh` 同步代码至 `dog:/home/unitree/as2_follow/`。
  - 核对 `/home/unitree/sdk_fresh/include/unitree/idl/ros2/PointCloud2_.hpp` 的字段命名空间与访问器是否与 `sensor_bridge.cpp` 一致，执行 `bash /home/unitree/as2_follow/sdk_tools/build.sh` 编译。
  - 提高宿主机 UDP 缓冲（`net.core.rmem_max=26214400`）后运行只读检查：
    `/home/unitree/as2_follow/sdk_tools/bin/sensor_bridge --print`
    确认点云稳定 10 Hz、倒装外参校平后地面/高度带正常、能准确聚出人簇。
- [ ] **3. Dry-Run 验证规划与 180° 镜像防御**：
  - 启动 `bash /home/unitree/as2_follow/as2_follow_host/scripts/start_follow.sh --dry-run`（默认仅输出 `intended_vel` 不发控）。
  - 保持 UWB 遥控器处于 `joy_mode == 2`（手动模式），绕狗走动并轮询 `curl -s http://127.0.0.1:8090/follow/status`。
- [ ] **4. 核对 `sport_raw_bridge.cpp` 协议后再解锁实走**：
  - **严禁在未核对 `/home/unitree/ros2_ws/as2_nav/host_tools/sport_raw_bridge.cpp` 确切 UDP 报文格式（JSON 还是二进制 struct）前关闭 `dry_run`！**
  - 初次实走限速 `max_vx=0.50 m/s`、`require_stand_mode=true`，全程人工拿遥控器看护；后续按需接入狗头 D455（与机械臂 `/camera/*` D435 隔离）与宿主机 GPU 行人检测。
