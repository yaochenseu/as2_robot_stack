#!/usr/bin/env python3
"""Lightweight HTTP/JSON Agent Skill service for Unitree As2 active accompaniment.

Endpoints (default 0.0.0.0:8090):
  GET  /follow/status
  POST /follow/start       {"dry_run": bool, "max_vx": float, "preferred_side": 1|-1}
  POST /follow/stop
  POST /follow/estop
  POST /follow/clear_estop
  POST /follow/config      {"control_mode", "max_vx", "preferred_side", "camera_extrinsic", ...}
  GET  /follow/rua/state   Structured stroll/leash/corridor/owner/candidates state for external RUA
  GET  /follow/rua/frame.jpg  Latest head D455 RGB JPEG frame (+ intrinsics headers)
  POST /follow/rua/intent  Submit high-level RUA intent (lead_to / lead_dir / yield_pass / check_in / turn_back_find / stop_wait)
  POST /follow/rua/owner_feedback  Confirm or reject a tracked candidate track_id as true owner
"""

from __future__ import annotations

import argparse
import json
import pathlib
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

FOLLOW_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ROOT))

from as2_follow_host.host_runtime import (  # noqa: E402
    FollowHostRuntime,
    HostRuntimeConfig,
    NullVelocitySink,
    UdpSportVelocitySink,
)


def make_http_handler(runtime: FollowHostRuntime):
    class FollowSkillHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            raw = self.rfile.read(n).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def log_message(self, fmt: str, *args: Any) -> None:
            # Suppress noisy default HTTP access logs
            return

        def do_GET(self) -> None:
            path_only = self.path.split("?", 1)[0]
            if path_only == "/follow/status":
                self._send_json(200, runtime.status())
                return
            if path_only == "/follow/rua/state":
                self._send_json(200, runtime.get_rua_state())
                return
            if path_only == "/follow/rua/frame.jpg":
                jpg, meta = runtime.get_rua_frame_jpeg()
                if jpg is None:
                    self._send_json(503, meta)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("X-Frame-Seq", str(meta.get("seq", 0)))
                self.send_header("X-Frame-Ts", str(meta.get("ts", 0.0)))
                self.send_header("X-Camera-Intrinsics", json.dumps(meta, separators=(",", ":")))
                self.end_headers()
                self.wfile.write(jpg)
                return
            self._send_json(404, {"error": f"unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            if self.path == "/follow/start":
                ok, msg = runtime.start(
                    dry_run=body.get("dry_run"),
                    max_vx=body.get("max_vx"),
                    preferred_side=body.get("preferred_side"),
                )
                code = 200 if ok else 409
                self._send_json(code, {"ok": ok, "message": msg, "status": runtime.status()})
                return
            if self.path == "/follow/stop":
                st = runtime.stop()
                self._send_json(200, {"ok": True, "status": st})
                return
            if self.path == "/follow/estop":
                st = runtime.estop(reason=str(body.get("reason", "http_estop")))
                self._send_json(200, {"ok": True, "status": st})
                return
            if self.path == "/follow/clear_estop":
                st = runtime.clear_estop()
                self._send_json(200, {"ok": True, "status": st})
                return
            if self.path == "/follow/config":
                try:
                    st = runtime.update_config(body)
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "status": st})
                return
            if self.path == "/follow/rua/intent":
                try:
                    resp = runtime.submit_rua_intent(body)
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, resp)
                return
            if self.path == "/follow/rua/owner_feedback":
                try:
                    resp = runtime.submit_owner_feedback(body)
                except (ValueError, TypeError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, resp)
                return

            self._send_json(404, {"error": f"unknown endpoint: {self.path}"})

    return FollowSkillHandler


def create_http_server(
    runtime: FollowHostRuntime,
    host: str = "0.0.0.0",
    port: int = 8090,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, int(port)), make_http_handler(runtime))


def main(argv: Optional[Tuple[str, ...]] = None) -> int:
    default_cfg = pathlib.Path(__file__).resolve().parent / "config" / "follow_host.json"
    ap = argparse.ArgumentParser(description="Unitree As2 host-only accompaniment HTTP service")
    ap.add_argument("--config", type=pathlib.Path, default=default_cfg)
    ap.add_argument("--host", type=str, default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Force dry-run (zero UDP velocity)")
    ap.add_argument("--live", action="store_true", help="Allow live UDP velocity output when started")
    ap.add_argument("--autostart", action="store_true", help="Acquire FOLLOW lease immediately")
    args = ap.parse_args(argv)

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    rt_cfg, mv_cfg = HostRuntimeConfig.from_json(args.config)
    if args.dry_run:
        rt_cfg.dry_run = True
    elif args.live:
        rt_cfg.dry_run = False

    sink = (
        NullVelocitySink()
        if rt_cfg.dry_run
        else UdpSportVelocitySink(rt_cfg.sport_udp_host, rt_cfg.sport_udp_port)
    )
    runtime = FollowHostRuntime(rt_cfg, mv_cfg, sink=sink)
    runtime.start_udp_loop()
    if args.autostart:
        runtime.start(dry_run=rt_cfg.dry_run)

    http_host = args.host or str(raw.get("http_host", "0.0.0.0"))
    http_port = args.port if args.port is not None else int(raw.get("http_port", 8090))
    server = create_http_server(runtime, host=http_host, port=http_port)

    def _shutdown(signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    print(
        f"[follow_service] listening on http://{http_host}:{http_port} "
        f"(dry_run={rt_cfg.dry_run}, control_mode={rt_cfg.control_mode}, use_scan_planner={rt_cfg.use_scan_planner})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        runtime.stop_udp_loop()
        if hasattr(sink, "close"):
            sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
