#!/usr/bin/env python3
"""Black-box unit tests for as2_hmi cross-floor elevator integration."""
import asyncio
import importlib
import json
import os
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)


# ---------------------------------------------------------------------------
# Lightweight fallback stubs when running outside ROS2 / aiohttp environment
# ---------------------------------------------------------------------------

def _ensure_hmi_deps():
    # ROS2 / rclpy stubs if missing (check full set including subpackages so
    # sibling test modules' partial stubs do not shadow missing modules)
    try:
        import rclpy  # noqa: F401
        from rclpy.executors import MultiThreadedExecutor  # noqa: F401
        from std_srvs.srv import Trigger  # noqa: F401
        from std_msgs.msg import Bool, Float32, String  # noqa: F401
        from geometry_msgs.msg import Twist, PoseStamped, PoseArray, Pose  # noqa: F401
        from nav_msgs.msg import Path  # noqa: F401
        from sensor_msgs.msg import PointField  # noqa: F401
    except ModuleNotFoundError:
        class _StubTimeMsg:
            def __init__(self, sec=0, nanosec=0):
                self.sec = sec
                self.nanosec = nanosec

        class _StubHeader:
            def __init__(self):
                self.stamp = _StubTimeMsg()
                self.frame_id = ""

        class _StubVec3:
            def __init__(self, x=0.0, y=0.0, z=0.0):
                self.x = x
                self.y = y
                self.z = z

        class _StubQuat:
            def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
                self.x = x
                self.y = y
                self.z = z
                self.w = w

        class _StubPose:
            def __init__(self):
                self.position = _StubVec3()
                self.orientation = _StubQuat()

        class _StubPoseStamped:
            def __init__(self):
                self.header = _StubHeader()
                self.pose = _StubPose()

        class _StubPoseWithCov:
            def __init__(self):
                self.pose = _StubPose()

        class _StubPoseWithCovarianceStamped:
            def __init__(self):
                self.header = _StubHeader()
                self.pose = _StubPoseWithCov()

        class _StubTwist:
            def __init__(self):
                self.linear = _StubVec3()
                self.angular = _StubVec3()

        class _StubBool:
            def __init__(self, data=False):
                self.data = data

        class _StubFloat32:
            def __init__(self, data=0.0):
                self.data = data

        class _StubString:
            def __init__(self, data=""):
                self.data = data

        class _StubNode:
            def __init__(self, *a, **k):
                pass

        class _StubQoSProfile:
            def __init__(self, **k):
                pass

        class _StubReliabilityPolicy:
            RELIABLE = 1

        class _StubDurabilityPolicy:
            TRANSIENT_LOCAL = 1

        def _ensure_pkg(name):
            mod = sys.modules.get(name)
            if mod is None:
                mod = types.ModuleType(name)
                mod.__path__ = []
                sys.modules[name] = mod
            elif not hasattr(mod, "__path__"):
                mod.__path__ = []
            return mod

        rclpy_mod = _ensure_pkg("rclpy")
        rclpy_mod.init = lambda *a, **k: None
        if "rclpy.node" not in sys.modules:
            rclpy_node = types.ModuleType("rclpy.node")
            rclpy_node.Node = _StubNode
            sys.modules["rclpy.node"] = rclpy_node
        rclpy_mod.node = sys.modules["rclpy.node"]
        if "rclpy.qos" not in sys.modules:
            rclpy_qos = types.ModuleType("rclpy.qos")
            rclpy_qos.QoSProfile = _StubQoSProfile
            rclpy_qos.ReliabilityPolicy = _StubReliabilityPolicy
            rclpy_qos.DurabilityPolicy = _StubDurabilityPolicy
            rclpy_qos.qos_profile_sensor_data = object()
            sys.modules["rclpy.qos"] = rclpy_qos
        rclpy_mod.qos = sys.modules["rclpy.qos"]
        rclpy_exec = types.ModuleType("rclpy.executors")
        rclpy_exec.MultiThreadedExecutor = object
        sys.modules["rclpy.executors"] = rclpy_exec
        rclpy_mod.executors = rclpy_exec

        _ensure_pkg("nav_msgs")
        nav_msg = sys.modules.get("nav_msgs.msg") or types.ModuleType("nav_msgs.msg")
        nav_msg.Odometry = getattr(nav_msg, "Odometry", object)
        nav_msg.Path = object
        sys.modules["nav_msgs.msg"] = nav_msg

        _ensure_pkg("sensor_msgs")
        sensor_msg = sys.modules.get("sensor_msgs.msg") or types.ModuleType("sensor_msgs.msg")
        sensor_msg.PointCloud2 = getattr(sensor_msg, "PointCloud2", object)
        sensor_msg.PointField = getattr(sensor_msg, "PointField", object)
        sys.modules["sensor_msgs.msg"] = sensor_msg

        _ensure_pkg("geometry_msgs")
        geom_msg = sys.modules.get("geometry_msgs.msg") or types.ModuleType("geometry_msgs.msg")
        geom_msg.Twist = _StubTwist
        geom_msg.PoseStamped = _StubPoseStamped
        geom_msg.PoseWithCovarianceStamped = getattr(geom_msg, "PoseWithCovarianceStamped", _StubPoseWithCovarianceStamped)
        geom_msg.PoseArray = object
        geom_msg.Pose = _StubPose
        sys.modules["geometry_msgs.msg"] = geom_msg

        _ensure_pkg("std_msgs")
        std_msg = sys.modules.get("std_msgs.msg") or types.ModuleType("std_msgs.msg")
        std_msg.Bool = getattr(std_msg, "Bool", _StubBool)
        std_msg.Float32 = _StubFloat32
        std_msg.String = getattr(std_msg, "String", _StubString)
        sys.modules["std_msgs.msg"] = std_msg

        _ensure_pkg("std_srvs")
        std_srvs_srv = types.ModuleType("std_srvs.srv")
        std_srvs_srv.Trigger = SimpleNamespace(Request=object)
        sys.modules["std_srvs.srv"] = std_srvs_srv

        _ensure_pkg("diagnostic_msgs")
        diag_msg = sys.modules.get("diagnostic_msgs.msg") or types.ModuleType("diagnostic_msgs.msg")
        diag_msg.DiagnosticArray = getattr(diag_msg, "DiagnosticArray", object)
        sys.modules["diagnostic_msgs.msg"] = diag_msg

        _ensure_pkg("tf2_ros")

    # ament_index_python stub if missing
    try:
        import ament_index_python.packages  # noqa: F401
    except ModuleNotFoundError:
        class _StubPackageNotFoundError(Exception):
            pass

        ament_mod = types.ModuleType("ament_index_python")
        ament_pkg = types.ModuleType("ament_index_python.packages")
        ament_pkg.PackageNotFoundError = _StubPackageNotFoundError

        def _missing_pkg(name):
            raise _StubPackageNotFoundError(name)

        ament_pkg.get_package_share_directory = _missing_pkg
        sys.modules["ament_index_python"] = ament_mod
        sys.modules["ament_index_python.packages"] = ament_pkg

    # aiohttp stub if missing
    has_real_aiohttp = True
    try:
        import aiohttp  # noqa: F401
    except ModuleNotFoundError:
        has_real_aiohttp = False

        class _StubWSMsgType:
            TEXT = 1

        class _StubWebSocketResponse:
            def __init__(self):
                self.closed = False
                self.sent = []

            async def prepare(self, request):
                return self

            async def send_json(self, obj):
                self.sent.append(obj)

        class _StubResponse:
            def __init__(self, status=200, text="", headers=None):
                self.status = status
                self.text = text
                self.headers = headers or {}

        web_mod = types.ModuleType("aiohttp.web")
        web_mod.WebSocketResponse = _StubWebSocketResponse
        web_mod.Response = _StubResponse
        web_mod.FileResponse = lambda p, **k: _StubResponse(status=200, headers=k.get("headers"))
        web_mod.Application = dict
        web_mod.run_app = lambda *a, **k: None

        aio_mod = types.ModuleType("aiohttp")
        aio_mod.web = web_mod
        aio_mod.WSMsgType = _StubWSMsgType
        sys.modules["aiohttp"] = aio_mod
        sys.modules["aiohttp.web"] = web_mod

    return has_real_aiohttp


HAS_REAL_AIOHTTP = _ensure_hmi_deps()

import rclpy.node  # noqa: E402
import ament_index_python.packages as ament_pkgs  # noqa: E402
from std_msgs.msg import String  # noqa: E402
import as2_hmi.hmi_server as hmi_server  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------

class _FakePublisher:
    def __init__(self, topic: str):
        self.topic = topic
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


def _fresh_state():
    return {
        "lock": threading.Lock(),
        "points": [],
        "precision_mode": False,
        "align_is_precision": False,
        "align_hold": 0,
        "floor_version": 1,
        "floor_id": "",
        "floors": [],
        "fsm_enabled": False,
        "fsm_state": "",
        "fsm_msg": "",
        "in_transit": False,
        "last_dz_m": None,
        "last_dyaw_deg": None,
    }


@pytest.fixture
def make_hmi_node(tmp_path, monkeypatch):
    def _factory():
        state = _fresh_state()
        pubs = {}
        subs = {}
        params = {
            "points_file": str(tmp_path / "points.json"),
            "map_image": str(tmp_path / "map.png"),
            "map_meta": str(tmp_path / "map_meta.json"),
        }

        monkeypatch.setattr(rclpy.node.Node, "__init__", lambda self, *a, **k: None)
        monkeypatch.setattr(
            rclpy.node.Node,
            "declare_parameter",
            lambda self, name, default: SimpleNamespace(value=params.get(name, default)),
            raising=False,
        )

        def _create_pub(self, msg_type, topic, qos):
            pub = _FakePublisher(topic)
            pubs[topic] = pub
            return pub

        def _create_sub(self, msg_type, topic, cb, qos):
            subs[topic] = cb
            return cb

        monkeypatch.setattr(rclpy.node.Node, "create_publisher", _create_pub, raising=False)
        monkeypatch.setattr(rclpy.node.Node, "create_subscription", _create_sub, raising=False)
        monkeypatch.setattr(
            rclpy.node.Node,
            "create_client",
            lambda self, srv_type, name: SimpleNamespace(wait_for_service=lambda timeout_sec=1.0: False),
            raising=False,
        )
        monkeypatch.setattr(
            rclpy.node.Node,
            "get_logger",
            lambda self: SimpleNamespace(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None),
            raising=False,
        )
        monkeypatch.setattr(
            rclpy.node.Node,
            "get_clock",
            lambda self: SimpleNamespace(
                now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=100, nanosec=0))
            ),
            raising=False,
        )

        node = hmi_server.RosNode(state)
        node._test_pubs = pubs
        node._test_subs = subs
        return node, state

    return _factory


# ===========================================================================
# Tests
# ===========================================================================

def test_import_hmi_server_package_not_found_fallback(monkeypatch):
    """Verify hmi_server imports cleanly when ament_index_python raises PackageNotFoundError."""
    pkg_err = getattr(ament_pkgs, "PackageNotFoundError", Exception)

    def _raise_not_found(_name):
        raise pkg_err("as2_hmi not in ament index")

    monkeypatch.setattr(ament_pkgs, "get_package_share_directory", _raise_not_found)
    reloaded = importlib.reload(hmi_server)

    expected_static = os.path.join(os.path.dirname(reloaded.__file__), "static")
    assert reloaded.WEB_DIR == expected_static
    assert os.path.isdir(reloaded.WEB_DIR)


def test_state_snapshot_elevator_status_and_telemetry(make_hmi_node):
    node, state = make_hmi_node()
    with state["lock"]:
        state["in_transit"] = True
        state["fsm_enabled"] = True
        state["fsm_state"] = "S3_IN_ELEVATOR_TRANSIT"
        state["fsm_msg"] = "乘梯隔离中"
        state["floor_id"] = "floor1"
        state["floors"] = ["floor1", "floor5"]
        state["last_dz_m"] = 15.62
        state["last_dyaw_deg"] = -1.5

    snap = hmi_server.state_snapshot(state, node, cloud=None)
    assert snap["status"] == "ELEVATOR"
    assert snap["in_transit"] is True
    assert snap["reloc_msg"] == "乘梯隔离中"
    assert snap["floor_id"] == "floor1"
    assert snap["floors"] == ["floor1", "floor5"]
    assert snap["fsm_enabled"] is True
    assert snap["fsm_state"] == "S3_IN_ELEVATOR_TRANSIT"
    assert snap["last_dz_m"] == pytest.approx(15.62)
    assert snap["last_dyaw_deg"] == pytest.approx(-1.5)

    # ESTOP takes precedence over ELEVATOR
    node.estop = True
    snap_estop = hmi_server.state_snapshot(state, node, cloud=None)
    assert snap_estop["status"] == "ESTOP"


def test_on_fsm_state_propagates_dz_dyaw_and_fields(make_hmi_node):
    node, state = make_hmi_node()
    payload = {
        "enabled": True,
        "state": "S4_DOOR_OPEN_RELOCALIZING",
        "current_floor": "floor1",
        "floors": ["floor1", "floor5"],
        "in_transit": True,
        "message": "检测到开门",
        "last_dz_m": 15.625,
        "last_dyaw_deg": -2.3,
    }
    node.on_fsm_state(String(data=json.dumps(payload)))

    with state["lock"]:
        assert state["fsm_enabled"] is True
        assert state["fsm_state"] == "S4_DOOR_OPEN_RELOCALIZING"
        assert state["fsm_msg"] == "检测到开门"
        assert state["in_transit"] is True
        assert state["floors"] == ["floor1", "floor5"]
        assert state["floor_id"] == "floor1"
        assert state["last_dz_m"] == pytest.approx(15.625)
        assert state["last_dyaw_deg"] == pytest.approx(-2.3)

    snap = hmi_server.state_snapshot(state, node, cloud=None)
    assert snap["last_dz_m"] == pytest.approx(15.625)
    assert snap["last_dyaw_deg"] == pytest.approx(-2.3)


def test_on_floor_switch_increments_version_and_resets_align_state(make_hmi_node, tmp_path):
    node, state = make_hmi_node()
    img5 = tmp_path / "floor5_map.png"
    meta5 = tmp_path / "floor5_meta.json"
    pts5 = tmp_path / "floor5_points.json"
    img5.write_bytes(b"PNG")
    meta5.write_text("{}", encoding="utf-8")
    pts5.write_text(json.dumps([{"name": "elev_door", "x": 1.0, "y": 2.0, "yaw": 0.0}]), encoding="utf-8")

    with state["lock"]:
        state["floor_version"] = 1
        state["floor_id"] = "floor1"
        state["goal"] = {"x": 5.0, "y": 6.0, "yaw": 0.0}
        state["started"] = True
        state["path"] = [[0.0, 0.0], [5.0, 6.0]]
        state["aligning"] = True
        state["aligned_goal"] = True
        state["align_hold"] = 5
    node.bad_align_streak = 7
    node.reinit_requested = True

    msg = {
        "floor_id": "floor5",
        "map_image": str(img5),
        "map_meta": str(meta5),
        "points_file": str(pts5),
        "map_pcd": "/maps/floor5_sor.pcd",
    }
    node.on_floor_switch(String(data=json.dumps(msg)))

    with state["lock"]:
        assert state["floor_version"] == 2
        assert state["floor_id"] == "floor5"
        assert state["map_path"] == "/maps/floor5_sor.pcd"
        assert state["goal"] is None
        assert state["started"] is False
        assert state["path"] == []
        assert state["aligning"] is False
        assert state["aligned_goal"] is False
        assert state["align_hold"] == 0
        assert len(state["points"]) == 1

    assert node.bad_align_streak == 0
    assert node.reinit_requested is False
    assert node.map_image == str(img5)
    assert node.map_meta == str(meta5)

    # Verify align stop / re-enable signals published
    assert len(node._test_pubs["/align_cmd_vel"].messages) >= 1
    tw = node._test_pubs["/align_cmd_vel"].messages[-1]
    assert tw.linear.x == 0.0 and tw.linear.y == 0.0 and tw.angular.z == 0.0
    assert len(node._test_pubs["/align_enable"].messages) >= 1
    assert node._test_pubs["/align_enable"].messages[-1].data is True


def test_ws_handler_set_floor_forwarding(make_hmi_node):
    node, state = make_hmi_node()
    with state["lock"]:
        state["floors"] = ["floor1", "floor5"]
        state["floor_id"] = "floor1"

    if HAS_REAL_AIOHTTP:
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        async def _run():
            app = web.Application()
            app["node"] = node
            app["state"] = state
            app.router.add_get("/ws", hmi_server.ws_handler)

            async with TestClient(TestServer(app)) as client:
                async with client.ws_connect("/ws") as ws:
                    snap = await ws.receive_json()
                    assert snap["type"] == "state"
                    await ws.send_json({"type": "set_floor", "floor_id": "floor5", "use_prior": False})
                    await asyncio.sleep(0.05)
                    await ws.send_json({"type": "set_floor", "floor_id": "floor1", "use_prior": True})
                    await asyncio.sleep(0.05)

        asyncio.run(_run())
    else:
        from aiohttp import WSMsgType

        class _FakeWS:
            def __init__(self, incoming):
                self.closed = False
                self.sent = []
                self._incoming = list(incoming)

            async def prepare(self, _req):
                return self

            async def send_json(self, obj):
                self.sent.append(obj)

            def __aiter__(self):
                self._it = iter(self._incoming)
                return self

            async def __anext__(self):
                await asyncio.sleep(0)
                try:
                    return next(self._it)
                except StopIteration:
                    self.closed = True
                    await asyncio.sleep(0.15)
                    raise StopAsyncIteration

        incoming = [
            SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps({"type": "set_floor", "floor_id": "floor5", "use_prior": False})),
            SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps({"type": "set_floor", "floor_id": "floor1", "use_prior": True})),
        ]
        fake_ws = _FakeWS(incoming)
        orig_ws_cls = hmi_server.web.WebSocketResponse
        hmi_server.web.WebSocketResponse = lambda: fake_ws
        try:
            req = SimpleNamespace(app={"node": node, "state": state})
            asyncio.run(hmi_server.ws_handler(req))
        finally:
            hmi_server.web.WebSocketResponse = orig_ws_cls

    msgs = [json.loads(m.data) for m in node._test_pubs["/elevator_fsm/manual_floor"].messages]
    assert msgs == [
        {"floor_id": "floor5", "use_prior": False},
        {"floor_id": "floor1", "use_prior": True},
    ]


def _run_one_loop_iteration(coro_fn, app, monkeypatch):
    """Run an infinite async loop function for exactly one sleep iteration."""
    calls = {"n": 0}

    class _StopLoop(BaseException):
        pass

    async def _one_sleep(_sec):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise _StopLoop()

    monkeypatch.setattr(asyncio, "sleep", _one_sleep)
    try:
        asyncio.run(coro_fn(app))
    except _StopLoop:
        pass


def test_auto_relocalize_loop_suppression_guards(make_hmi_node, monkeypatch):
    def _setup_case(in_transit=False, fsm_state="S0_NORMAL_NAV", fsm_enabled=False, floor_version=1):
        node, state = make_hmi_node()
        node.auto_relocalize = True
        node.cloud_wall_t = time.time()
        node.last_reloc_attempt = 0.0
        node.in_transit = in_transit
        with state["lock"]:
            state["pose"] = None  # would trigger need_reloc=True if not suppressed
            state["relocalizing"] = False
            state["fsm_state"] = fsm_state
            state["fsm_enabled"] = fsm_enabled
            state["floor_version"] = floor_version
            state["in_transit"] = in_transit
        triggered = {"count": 0}
        monkeypatch.setattr(node, "trigger_relocalize", lambda: triggered.__setitem__("count", triggered["count"] + 1))
        _run_one_loop_iteration(hmi_server.auto_relocalize_loop, {"node": node, "state": state}, monkeypatch)
        return triggered["count"]

    # Suppressed when in_transit
    assert _setup_case(in_transit=True) == 0
    # Suppressed when in S_RECOVERY
    assert _setup_case(in_transit=False, fsm_state="S_RECOVERY") == 0
    # Allowed after floor switch in S0_NORMAL_NAV now that G2 hot-reloads with the floor
    assert _setup_case(in_transit=False, fsm_state="S0_NORMAL_NAV", fsm_enabled=True, floor_version=2) == 1
    # Positive control: allowed on initial floor when not in transit or S_RECOVERY
    assert _setup_case(in_transit=False, fsm_state="S0_NORMAL_NAV", fsm_enabled=False, floor_version=1) == 1


def test_stuck_recovery_loop_in_transit_suppression(make_hmi_node, monkeypatch):
    def _setup_case(in_transit: bool):
        node, state = make_hmi_node()
        node.in_transit = in_transit
        node.last_motion_t = 0.0
        node.last_recover_t = 0.0
        with state["lock"]:
            state["goal"] = {"x": 10.0, "y": 0.0, "yaw": 0.0}
            state["started"] = True
            state["pose"] = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "t": time.time()}
            state["aligning"] = False
            state["in_transit"] = in_transit
        republished = {"count": 0}
        monkeypatch.setattr(node, "republish_goal", lambda: republished.__setitem__("count", republished["count"] + 1))
        _run_one_loop_iteration(hmi_server.stuck_recovery_loop, {"node": node, "state": state}, monkeypatch)
        return republished["count"]

    # Suppressed when in_transit
    assert _setup_case(in_transit=True) == 0
    # Positive control: triggers republish_goal when not in_transit
    assert _setup_case(in_transit=False) == 1


def test_hmi_publish_initial_pose_cloud_stamp_none_guard(make_hmi_node):
    node, _ = make_hmi_node()
    node.cloud_stamp = None
    pose = SimpleNamespace(
        position=SimpleNamespace(x=1.0, y=2.0, z=0.0),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    ret = node._publish_initial_pose(pose)
    assert ret is False


def test_on_request_relocalize_triggers_g2_after_service_ready(make_hmi_node, monkeypatch):
    node, _ = make_hmi_node()
    node.in_transit = True  # FSM is in S5_STATIONARY_RELOC (in_transit=True)
    waited = {"n": 0}
    triggered = {"n": 0}
    node.reloc_client = SimpleNamespace(
        wait_for_service=lambda timeout_sec=0.5: waited.__setitem__("n", waited["n"] + 1) or True
    )
    monkeypatch.setattr(node, "trigger_relocalize", lambda: triggered.__setitem__("n", triggered["n"] + 1) or True)

    node.on_request_relocalize(String(data=json.dumps({"floor_id": "floor5", "reason": "post_exit_stationary_g2"})))
    deadline = time.time() + 2.0
    while time.time() < deadline and triggered["n"] == 0:
        time.sleep(0.02)
    assert waited["n"] >= 1
    assert triggered["n"] == 1
    assert len(node._test_pubs["/initialpose"].messages) == 0


def test_hmi_auto_entry_disabled_normal_nav_and_manual_floor(make_hmi_node, monkeypatch):
    """Regression: auto_entry_enabled=False in S0 keeps HMI operational and manual set_floor working."""
    node, state = make_hmi_node()
    node.on_fsm_state(
        String(
            data=json.dumps(
                {
                    "enabled": True,
                    "auto_entry_enabled": False,
                    "state": "S0_NORMAL_NAV",
                    "current_floor": "floor1",
                    "floors": ["floor1", "floor5"],
                    "in_transit": False,
                    "message": "就绪（自动进梯已关闭，仅手动切层）",
                }
            )
        )
    )

    with state["lock"]:
        assert state["fsm_enabled"] is True
        assert state["auto_entry_enabled"] is False
        assert state["in_transit"] is False
        state["pose"] = {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "t": time.time(),
        }

    snap = hmi_server.state_snapshot(state, node, cloud=None)
    assert snap["status"] != "ELEVATOR"
    assert snap["status"] == "IDLE"
    assert snap["in_transit"] is False
    assert snap["auto_entry_enabled"] is False

    # auto_relocalize_loop must NOT be suppressed in S0_NORMAL_NAV with auto_entry_enabled=False
    node.auto_relocalize = True
    node.cloud_wall_t = time.time()
    node.last_reloc_attempt = 0.0
    with state["lock"]:
        state["pose"] = None
        state["relocalizing"] = False
    reloc_calls = {"n": 0}
    with monkeypatch.context() as mp:
        mp.setattr(node, "trigger_relocalize", lambda: reloc_calls.__setitem__("n", reloc_calls["n"] + 1))
        _run_one_loop_iteration(hmi_server.auto_relocalize_loop, {"node": node, "state": state}, mp)
    assert reloc_calls["n"] == 1

    # stuck_recovery_loop must NOT be suppressed in S0_NORMAL_NAV with auto_entry_enabled=False
    node.last_motion_t = 0.0
    node.last_recover_t = 0.0
    with state["lock"]:
        state["goal"] = {"x": 10.0, "y": 0.0, "yaw": 0.0}
        state["started"] = True
        state["pose"] = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "t": time.time()}
        state["aligning"] = False
    repub_calls = {"n": 0}
    with monkeypatch.context() as mp:
        mp.setattr(node, "republish_goal", lambda: repub_calls.__setitem__("n", repub_calls["n"] + 1))
        _run_one_loop_iteration(hmi_server.stuck_recovery_loop, {"node": node, "state": state}, mp)
    assert repub_calls["n"] == 1

    # ws_handler set_floor still publishes /elevator_fsm/manual_floor
    if HAS_REAL_AIOHTTP:
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        async def _run():
            app = web.Application()
            app["node"] = node
            app["state"] = state
            app.router.add_get("/ws", hmi_server.ws_handler)
            async with TestClient(TestServer(app)) as client:
                async with client.ws_connect("/ws") as ws:
                    await ws.receive_json()
                    await ws.send_json({"type": "set_floor", "floor_id": "floor5", "use_prior": True})
                    await asyncio.sleep(0.05)

        asyncio.run(_run())
    else:
        from aiohttp import WSMsgType

        class _FakeWS:
            def __init__(self, incoming):
                self.closed = False
                self.sent = []
                self._incoming = list(incoming)

            async def prepare(self, _req):
                return self

            async def send_json(self, obj):
                self.sent.append(obj)

            def __aiter__(self):
                self._it = iter(self._incoming)
                return self

            async def __anext__(self):
                await asyncio.sleep(0)
                try:
                    return next(self._it)
                except StopIteration:
                    self.closed = True
                    await asyncio.sleep(0.15)
                    raise StopAsyncIteration

        incoming = [
            SimpleNamespace(
                type=WSMsgType.TEXT,
                data=json.dumps({"type": "set_floor", "floor_id": "floor5", "use_prior": True}),
            )
        ]
        fake_ws = _FakeWS(incoming)
        orig_ws_cls = hmi_server.web.WebSocketResponse
        hmi_server.web.WebSocketResponse = lambda: fake_ws
        try:
            req = SimpleNamespace(app={"node": node, "state": state})
            asyncio.run(hmi_server.ws_handler(req))
        finally:
            hmi_server.web.WebSocketResponse = orig_ws_cls

    msgs = [json.loads(m.data) for m in node._test_pubs["/elevator_fsm/manual_floor"].messages]
    assert msgs == [{"floor_id": "floor5", "use_prior": True}]
