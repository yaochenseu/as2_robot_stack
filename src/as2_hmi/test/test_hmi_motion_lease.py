#!/usr/bin/env python3
"""Unit tests for hmi_server.py NAV motion lease acquisition, docking renewal, and release."""
import asyncio
import json
import os
import sys
import time

TEST_DIR = os.path.dirname(__file__)
PKG_ROOT = os.path.abspath(os.path.join(TEST_DIR, ".."))
for p in (PKG_ROOT, TEST_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_hmi_elevator as base_hmi  # noqa: E402
from test_hmi_elevator import make_hmi_node  # noqa: F401, E402
import as2_hmi.hmi_server as hmi_server  # noqa: E402


def test_hmi_acquire_renew_and_release_nav_lease(make_hmi_node, tmp_path, monkeypatch):
    lease_path = tmp_path / "as2_motion_lease.json"
    monkeypatch.setenv("AS2_MOTION_LEASE_PATH", str(lease_path))
    monkeypatch.setattr(hmi_server, "_LAST_NAV_RENEW_T", 0.0)

    node, state = make_hmi_node()

    # 1. Acquire NAV on start
    data = hmi_server.acquire_nav_lease(reason="as2_nav_start", now=1000.0)
    assert data["owner"] == "NAV"
    on_disk = json.loads(lease_path.read_text(encoding="utf-8"))
    assert on_disk["owner"] == "NAV"
    assert on_disk["expires_at"] > 1000.0

    # 2. During precision docking (ARRIVED + aligning=True), sync_nav_lease_for_state renews NAV
    with state["lock"]:
        state["nav_lease_active"] = True
        state["started"] = True
        state["aligning"] = True
        state["pose"] = {"x": 1.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "t": time.time()}
        state["goal"] = {"x": 1.1, "y": 0.0, "yaw": 0.0}
    hmi_server.sync_nav_lease_for_state(state, node, now=1001.0)
    renewed = json.loads(lease_path.read_text(encoding="utf-8"))
    assert renewed["owner"] == "NAV"
    assert renewed["updated_at"] == 1001.0

    # 3. Precision align completion releases NAV -> IDLE
    hmi_server._finish_precision_align(node, state, "done")
    released = json.loads(lease_path.read_text(encoding="utf-8"))
    assert released["owner"] == "IDLE"
    assert released["expires_at"] == 0.0

    # 4. release_nav_lease must NOT clobber FOLLOW if FOLLOW currently holds the lease
    lease_path.write_text(json.dumps({"owner": "FOLLOW", "expires_at": 9e12, "seq": 10}), encoding="utf-8")
    assert hmi_server.release_nav_lease(reason="as2_nav_stop", now=1002.0) is False
    still_follow = json.loads(lease_path.read_text(encoding="utf-8"))
    assert still_follow["owner"] == "FOLLOW"


def test_hmi_ws_start_stop_clear_lease_lifecycle(make_hmi_node, tmp_path, monkeypatch):
    lease_path = tmp_path / "as2_motion_lease.json"
    monkeypatch.setenv("AS2_MOTION_LEASE_PATH", str(lease_path))
    monkeypatch.setattr(hmi_server, "_LAST_NAV_RENEW_T", 0.0)

    node, state = make_hmi_node()
    with state["lock"]:
        state["pose"] = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "t": time.time()}
        state["goal"] = {"x": 3.0, "y": 0.0, "yaw": 0.0}
    monkeypatch.setattr(node, "publish_start", lambda: True)

    class _FakeMsg:
        def __init__(self, payload):
            self.type = hmi_server.WSMsgType.TEXT
            self.data = json.dumps(payload)

    class _FakeWS:
        closed = True

        def __init__(self, msgs):
            self._msgs = list(msgs)

        async def prepare(self, _req):
            return None

        async def send_json(self, _data):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._msgs:
                raise StopAsyncIteration
            return self._msgs.pop(0)

    async def _run():
        import types
        req = types.SimpleNamespace(app={"node": node, "state": state})
        orig_ws = hmi_server.web.WebSocketResponse

        ws_start = _FakeWS([_FakeMsg({"type": "start"})])
        monkeypatch.setattr(hmi_server.web, "WebSocketResponse", lambda: ws_start)
        await hmi_server.ws_handler(req)
        d1 = json.loads(lease_path.read_text(encoding="utf-8"))
        assert d1["owner"] == "NAV"
        assert state["started"] is True

        ws_stop = _FakeWS([_FakeMsg({"type": "stop"})])
        monkeypatch.setattr(hmi_server.web, "WebSocketResponse", lambda: ws_stop)
        await hmi_server.ws_handler(req)
        d2 = json.loads(lease_path.read_text(encoding="utf-8"))
        assert d2["owner"] == "IDLE"
        assert d2["expires_at"] == 0.0

        monkeypatch.setattr(hmi_server.web, "WebSocketResponse", orig_ws)

    asyncio.run(_run())


def test_hmi_multi_thread_atomic_lease_write_no_race(tmp_path):
    import threading

    lease_path = tmp_path / "as2_motion_lease.json"
    errors = []
    barrier = threading.Barrier(4)

    def _worker(idx):
        try:
            barrier.wait(timeout=3.0)
            for k in range(30):
                hmi_server._write_motion_lease_atomic(
                    str(lease_path),
                    {"owner": "NAV", "worker": idx, "seq": k, "expires_at": 9e12},
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)
    assert errors == []
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []
    assert json.loads(lease_path.read_text(encoding="utf-8"))["owner"] == "NAV"
