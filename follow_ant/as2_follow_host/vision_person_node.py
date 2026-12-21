#!/usr/bin/env python3
"""Head RealSense D435i/D455 + YOLOv8-Pose (TensorRT FP16 / PyTorch) + 3D Pose Geometry node.

Reads aligned RGB-D frames from /dev/shm/as2_head_rgbd.bin (auto-detecting 48B RGB8
from ShmRGBDWriter and 52B BGR8 from C++ d435_grabber with mandatory seq tear guard),
runs YOLOv8-Pose (TensorRT .engine or Ultralytics .pt fallback), computes 3D pose
features via person_pose_geometry (torso_yaw_base_deg, pointing_active/yaw, vel_xy,
posture_hint) + HSV appearance signatures, and streams JSON UDP packets to 127.0.0.1:9997.

Compatible with Jetson Orin NX Ubuntu 20.04 Python 3.8.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pathlib
import signal
import socket
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

FOLLOW_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ROOT))

from as2_follow_host.person_pose_geometry import (  # noqa: E402
    PoseHistoryTracker,
    extract_person_pose_features,
)

SHM_MAGIC = 0x52474244  # 'RGBD'
SHM_VERSION = 1
SHM_HDR_48_STRUCT = struct.Struct("<IIQdIIffff")
SHM_HDR_52_STRUCT = struct.Struct("<IIQdIIfffff")
SHM_HDR_STRUCT = SHM_HDR_52_STRUCT  # backward-compat alias


def resolve_color_format(color_format: Optional[str], hdr_size: int) -> str:
    """Resolve effective pixel order ('rgb' or 'bgr') from flag/env and header size."""
    raw = color_format if color_format is not None else os.environ.get("AS2_SHM_COLOR_FORMAT", "auto")
    fmt = str(raw or "auto").strip().lower()
    if fmt in ("rgb", "bgr"):
        return fmt
    # auto: 48B comes from ShmRGBDWriter (RGB8), 52B comes from C++ d435_grabber (BGR8)
    return "rgb" if int(hdr_size) == 48 else "bgr"


def read_shm_frame(
    shm_path: str,
    *,
    color_format: Optional[str] = None,
    retries: int = 5,
    retry_sleep_s: float = 0.0015,
) -> Optional[Tuple[int, float, np.ndarray, np.ndarray, Tuple[float, float, float, float], float]]:
    """Read tear-free RGB-D frame from /dev/shm/as2_head_rgbd.bin (auto 48B/52B + seq1==seq2 guard).

    Always returns color image in BGR8 order for OpenCV / HSV / detector compatibility.
    """
    p = pathlib.Path(shm_path)
    if not p.exists():
        return None

    for attempt in range(max(1, int(retries))):
        try:
            with open(p, "rb") as f:
                total_len = os.fstat(f.fileno()).st_size
                if total_len < SHM_HDR_48_STRUCT.size:
                    return None
                hdr1 = f.read(SHM_HDR_48_STRUCT.size)
                if len(hdr1) < SHM_HDR_48_STRUCT.size:
                    return None
                magic, ver, seq1, wall_t, w, h, fx, fy, cx, cy = SHM_HDR_48_STRUCT.unpack_from(hdr1, 0)
                if magic != SHM_MAGIC or ver != SHM_VERSION or w == 0 or h == 0:
                    return None
                if seq1 == 0:
                    if attempt + 1 < retries:
                        time.sleep(retry_sleep_s)
                    continue

                color_bytes = int(w) * int(h) * 3
                depth_bytes = int(w) * int(h) * 2
                size_48 = SHM_HDR_48_STRUCT.size + color_bytes + depth_bytes
                size_52 = SHM_HDR_52_STRUCT.size + color_bytes + depth_bytes

                if total_len == size_48:
                    hdr_size = SHM_HDR_48_STRUCT.size
                    depth_scale = 0.001
                elif total_len >= size_52:
                    hdr_size = SHM_HDR_52_STRUCT.size
                    extra = f.read(4)
                    if len(extra) < 4:
                        return None
                    depth_scale = float(struct.unpack("<f", extra)[0])
                    if not (math.isfinite(depth_scale) and depth_scale > 0.0):
                        depth_scale = 0.001
                else:
                    return None

                f.seek(hdr_size)
                payload = f.read(color_bytes + depth_bytes)
                if len(payload) < color_bytes + depth_bytes:
                    return None

                f.seek(0)
                hdr2 = f.read(16)
                if len(hdr2) < 16:
                    return None
                magic2, ver2, seq2 = struct.unpack_from("<IIQ", hdr2, 0)
                if magic2 != SHM_MAGIC or ver2 != SHM_VERSION or seq2 == 0 or seq2 != seq1:
                    if attempt + 1 < retries:
                        time.sleep(retry_sleep_s)
                    continue
        except OSError:
            return None

        img = np.frombuffer(payload, dtype=np.uint8, count=color_bytes, offset=0).reshape((h, w, 3)).copy()
        if resolve_color_format(color_format, hdr_size) == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        depth_u16 = (
            np.frombuffer(payload, dtype=np.uint16, count=int(w) * int(h), offset=color_bytes)
            .reshape((h, w))
            .copy()
        )
        return int(seq1), float(wall_t), img, depth_u16, (float(fx), float(fy), float(cx), float(cy)), float(depth_scale)

    return None


def letterbox_bgr(bgr: np.ndarray, size: int = 640) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize BGR image with aspect-ratio-preserving letterbox padding to (size, size)."""
    h, w = bgr.shape[:2]
    scale = min(float(size) / float(w), float(size) / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, (pad_x, pad_y)


def nms_boxes_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
    """Pure NumPy greedy NMS for [N, 4] xyxy boxes."""
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep: List[int] = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thresh]
    return keep


def decode_yolov8_persons(
    raw_out: np.ndarray,
    scale: float,
    pad: Tuple[int, int],
    img_w: int,
    img_h: int,
    conf_thresh: float = 0.42,
    iou_thresh: float = 0.45,
) -> List[Tuple[float, float, float, float, float]]:
    """Decode YOLOv8 (1, 84, 8400) or YOLOv8-Pose (1, 56, 8400) output for COCO person.

    Returns list of (x1, y1, x2, y2, conf) in original image pixel coordinates.
    """
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] in (56, 84):
        arr = arr.T
    person_scores = arr[:, 4]
    mask = person_scores >= conf_thresh
    if not np.any(mask):
        return []
    sel = arr[mask]
    scores = person_scores[mask]

    cx = sel[:, 0]
    cy = sel[:, 1]
    bw = sel[:, 2]
    bh = sel[:, 3]
    pad_x, pad_y = pad
    x1 = np.clip((cx - 0.5 * bw - pad_x) / scale, 0.0, float(img_w - 1))
    y1 = np.clip((cy - 0.5 * bh - pad_y) / scale, 0.0, float(img_h - 1))
    x2 = np.clip((cx + 0.5 * bw - pad_x) / scale, 0.0, float(img_w - 1))
    y2 = np.clip((cy + 0.5 * bh - pad_y) / scale, 0.0, float(img_h - 1))

    boxes = np.stack([x1, y1, x2, y2], axis=1)
    keep = nms_boxes_xyxy(boxes, scores, iou_thresh=iou_thresh)
    return [
        (float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3]), float(scores[i]))
        for i in keep
    ]


def decode_yolov8_pose_persons(
    raw_out: np.ndarray,
    scale: float,
    pad: Tuple[int, int],
    img_w: int,
    img_h: int,
    conf_thresh: float = 0.42,
    iou_thresh: float = 0.45,
) -> List[Tuple[float, float, float, float, float, Optional[np.ndarray]]]:
    """Decode YOLOv8-Pose (1, 56, 8400) or bbox-only (1, 84, 8400) output.

    Returns list of (x1, y1, x2, y2, conf, keypoints_17x3_or_None).
    """
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] in (56, 84):
        arr = arr.T
    is_pose = arr.shape[1] == 56
    person_scores = arr[:, 4]
    mask = person_scores >= conf_thresh
    if not np.any(mask):
        return []
    sel = arr[mask]
    scores = person_scores[mask]

    cx = sel[:, 0]
    cy = sel[:, 1]
    bw = sel[:, 2]
    bh = sel[:, 3]
    pad_x, pad_y = pad
    x1 = np.clip((cx - 0.5 * bw - pad_x) / scale, 0.0, float(img_w - 1))
    y1 = np.clip((cy - 0.5 * bh - pad_y) / scale, 0.0, float(img_h - 1))
    x2 = np.clip((cx + 0.5 * bw - pad_x) / scale, 0.0, float(img_w - 1))
    y2 = np.clip((cy + 0.5 * bh - pad_y) / scale, 0.0, float(img_h - 1))

    boxes = np.stack([x1, y1, x2, y2], axis=1)
    keep = nms_boxes_xyxy(boxes, scores, iou_thresh=iou_thresh)

    out: List[Tuple[float, float, float, float, float, Optional[np.ndarray]]] = []
    for i in keep:
        kp: Optional[np.ndarray] = None
        if is_pose:
            raw_kp = sel[i, 5:56].reshape((17, 3)).copy()
            raw_kp[:, 0] = np.clip((raw_kp[:, 0] - pad_x) / scale, 0.0, float(img_w - 1))
            raw_kp[:, 1] = np.clip((raw_kp[:, 1] - pad_y) / scale, 0.0, float(img_h - 1))
            kp = raw_kp
        out.append(
            (float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3]), float(scores[i]), kp)
        )
    return out


def backproject_person_3d(
    box: Tuple[float, float, float, float],
    depth_u16: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    depth_scale: float = 0.001,
    cam_tx: float = 0.30,
    cam_ty: float = 0.0,
    cam_yaw_rad: float = 0.0,
    min_depth_m: float = 0.35,
    max_depth_m: float = 7.5,
) -> Optional[Tuple[float, float, float, float]]:
    """Estimate person base_link (x, y, range_m, bearing_rad) from torso-center median depth."""
    x1, y1, x2, y2 = box
    h, w = depth_u16.shape[:2]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    rx1 = max(0, min(w - 1, int(round(x1 + 0.30 * bw))))
    rx2 = max(rx1 + 1, min(w, int(round(x1 + 0.70 * bw))))
    ry1 = max(0, min(h - 1, int(round(y1 + 0.22 * bh))))
    ry2 = max(ry1 + 1, min(h, int(round(y1 + 0.62 * bh))))

    patch = depth_u16[ry1:ry2, rx1:rx2].astype(np.float32) * float(depth_scale)
    valid = patch[(patch >= min_depth_m) & (patch <= max_depth_m)]
    if valid.size < 12:
        return None

    z_opt = float(np.percentile(valid, 35.0))
    fx, fy, cx, cy = intrinsics
    u_c = 0.5 * (x1 + x2)
    x_opt = (u_c - cx) * z_opt / max(fx, 1.0)

    lx = z_opt
    ly = -x_opt
    c_y, s_y = math.cos(cam_yaw_rad), math.sin(cam_yaw_rad)
    bx = cam_tx + c_y * lx - s_y * ly
    by = cam_ty + s_y * lx + c_y * ly
    rng = math.hypot(bx, by)
    bearing = math.atan2(by, bx)
    return float(bx), float(by), float(rng), float(bearing)


def extract_torso_color_sig(bgr: np.ndarray, box: Tuple[float, float, float, float]) -> Optional[List[float]]:
    """Extract compact 16-float normalized upper(8) + lower(8) Hue signature for host-side UWB-gated Re-ID."""
    h_img, w_img = bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if bw < 16.0 or bh < 32.0:
        return None

    ix1 = max(0, min(w_img - 1, int(round(x1 + 0.22 * bw))))
    ix2 = max(ix1 + 2, min(w_img, int(round(x1 + 0.78 * bw))))
    uy1 = max(0, min(h_img - 1, int(round(y1 + 0.18 * bh))))
    uy2 = max(uy1 + 2, min(h_img, int(round(y1 + 0.52 * bh))))
    ly1 = uy2
    ly2 = max(ly1 + 2, min(h_img, int(round(y1 + 0.82 * bh))))

    def _h8(crop: np.ndarray) -> List[float]:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten().astype(np.float32)
        s = float(hist.sum())
        if s > 1e-6:
            hist /= s
        return [round(float(v), 4) for v in hist]

    return _h8(bgr[uy1:uy2, ix1:ix2]) + _h8(bgr[ly1:ly2, ix1:ix2])


def color_sig_similarity(sig_a: List[float], sig_b: List[float]) -> float:
    """Compute similarity in [0, 1] between two 16-float upper/lower Hue signatures."""
    if len(sig_a) != 16 or len(sig_b) != 16:
        return 0.0
    a_u = np.asarray(sig_a[:8], dtype=np.float32)
    b_u = np.asarray(sig_b[:8], dtype=np.float32)
    a_l = np.asarray(sig_a[8:], dtype=np.float32)
    b_l = np.asarray(sig_b[8:], dtype=np.float32)
    bc_u = float(np.sum(np.sqrt(np.maximum(0.0, a_u * b_u))))
    bc_l = float(np.sum(np.sqrt(np.maximum(0.0, a_l * b_l))))
    d_u = math.sqrt(max(0.0, 1.0 - min(1.0, bc_u)))
    d_l = math.sqrt(max(0.0, 1.0 - min(1.0, bc_l)))
    d = 0.65 * d_u + 0.35 * d_l
    return float(max(0.0, min(1.0, math.exp(-2.4 * d))))


def extract_torso_hsv_hist(bgr: np.ndarray, box: Tuple[float, float, float, float]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract normalized upper-torso and lower-torso 2D Hue-Sat histograms."""
    h_img, w_img = bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if bw < 16.0 or bh < 32.0:
        return None

    ix1 = max(0, min(w_img - 1, int(round(x1 + 0.22 * bw))))
    ix2 = max(ix1 + 2, min(w_img, int(round(x1 + 0.78 * bw))))
    uy1 = max(0, min(h_img - 1, int(round(y1 + 0.18 * bh))))
    uy2 = max(uy1 + 2, min(h_img, int(round(y1 + 0.52 * bh))))
    ly1 = uy2
    ly2 = max(ly1 + 2, min(h_img, int(round(y1 + 0.82 * bh))))

    def _hist(crop: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).astype(np.float32)
        s = float(hist.sum())
        if s > 1e-6:
            hist /= s
        return hist

    return _hist(bgr[uy1:uy2, ix1:ix2]), _hist(bgr[ly1:ly2, ix1:ix2])


def hsv_appearance_score(
    tmpl: Tuple[np.ndarray, np.ndarray],
    cand: Tuple[np.ndarray, np.ndarray],
) -> float:
    """Compute similarity in [0, 1] via weighted Bhattacharyya distance."""
    d_up = float(cv2.compareHist(tmpl[0], cand[0], cv2.HISTCMP_BHATTACHARYYA))
    d_lo = float(cv2.compareHist(tmpl[1], cand[1], cv2.HISTCMP_BHATTACHARYYA))
    d = 0.65 * d_up + 0.35 * d_lo
    return float(max(0.0, min(1.0, math.exp(-2.4 * d))))


class TrtYoloV8Detector:
    """Zero-pycuda TensorRT 8.5 FP16 YOLOv8/YOLOv8-Pose detector using PyTorch CUDA tensors."""

    def __init__(self, engine_path: str, input_size: int = 640) -> None:
        import tensorrt as trt
        import torch

        self._torch = torch
        self.input_size = int(input_size)
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()

        self.in_idx = 0
        self.out_idx = 1
        for i in range(self.engine.num_bindings):
            if self.engine.binding_is_input(i):
                self.in_idx = i
            else:
                self.out_idx = i

        self.in_shape = tuple(self.engine.get_binding_shape(self.in_idx))
        self.out_shape = tuple(self.engine.get_binding_shape(self.out_idx))
        in_trt_dt = self.engine.get_binding_dtype(self.in_idx)
        out_trt_dt = self.engine.get_binding_dtype(self.out_idx)
        self.in_dtype = torch.float16 if in_trt_dt == trt.DataType.HALF else torch.float32
        self.out_dtype = torch.float16 if out_trt_dt == trt.DataType.HALF else torch.float32
        self.in_buf = torch.empty(self.in_shape, dtype=self.in_dtype, device="cuda")
        self.out_buf = torch.empty(self.out_shape, dtype=self.out_dtype, device="cuda")
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.in_idx] = int(self.in_buf.data_ptr())
        self.bindings[self.out_idx] = int(self.out_buf.data_ptr())
        self.stream = torch.cuda.current_stream()

    def _infer_raw(self, bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int], int, int]:
        img_h, img_w = bgr.shape[:2]
        canvas, scale, pad = letterbox_bgr(bgr, self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        t_in = self._torch.from_numpy(chw).to(dtype=self.in_dtype)
        self.in_buf[0].copy_(t_in, non_blocking=False)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=int(self.stream.cuda_stream))
        self.stream.synchronize()
        raw_out = self.out_buf.float().cpu().numpy()
        return raw_out, scale, pad, img_w, img_h

    def detect_persons(
        self,
        bgr: np.ndarray,
        conf_thresh: float = 0.42,
        iou_thresh: float = 0.45,
    ) -> List[Tuple[float, float, float, float, float]]:
        raw_out, scale, pad, img_w, img_h = self._infer_raw(bgr)
        return decode_yolov8_persons(raw_out, scale, pad, img_w, img_h, conf_thresh=conf_thresh, iou_thresh=iou_thresh)

    def detect_persons_pose(
        self,
        bgr: np.ndarray,
        conf_thresh: float = 0.42,
        iou_thresh: float = 0.45,
    ) -> List[Tuple[float, float, float, float, float, Optional[np.ndarray]]]:
        raw_out, scale, pad, img_w, img_h = self._infer_raw(bgr)
        return decode_yolov8_pose_persons(
            raw_out, scale, pad, img_w, img_h, conf_thresh=conf_thresh, iou_thresh=iou_thresh
        )


class UltralyticsYoloPoseDetector:
    """YOLOv8-Pose PyTorch / Ultralytics detector (.pt or .engine fallback)."""

    def __init__(self, model_path: str, input_size: int = 640, device: Optional[str] = None) -> None:
        import torch
        ultralytics_mod = importlib.import_module("ultralytics")

        self.model = ultralytics_mod.YOLO(str(model_path))
        self.input_size = int(input_size)
        if device is None:
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

    def detect_persons_pose(
        self,
        bgr: np.ndarray,
        conf_thresh: float = 0.42,
        iou_thresh: float = 0.45,
    ) -> List[Tuple[float, float, float, float, float, Optional[np.ndarray]]]:
        results = self.model.predict(
            source=bgr,
            imgsz=self.input_size,
            conf=float(conf_thresh),
            iou=float(iou_thresh),
            classes=[0],
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        res = results[0]
        boxes_obj = getattr(res, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return []
        xyxy = boxes_obj.xyxy.cpu().numpy()
        confs = boxes_obj.conf.cpu().numpy()
        kp_obj = getattr(res, "keypoints", None)
        kps_data = kp_obj.data.cpu().numpy() if (kp_obj is not None and kp_obj.data is not None) else None

        out: List[Tuple[float, float, float, float, float, Optional[np.ndarray]]] = []
        for idx in range(len(xyxy)):
            x1, y1, x2, y2 = [float(v) for v in xyxy[idx, :4]]
            c = float(confs[idx])
            kp: Optional[np.ndarray] = None
            if kps_data is not None and idx < len(kps_data):
                kp = np.asarray(kps_data[idx, :17, :3], dtype=np.float32)
            out.append((x1, y1, x2, y2, c, kp))
        return out


class _SimpleCamTracker:
    """Lightweight nearest-neighbor 2D track ID assignment for pose temporal history."""

    def __init__(self, max_dist_m: float = 0.85, max_age_s: float = 1.0) -> None:
        self.max_dist_m = float(max_dist_m)
        self.max_age_s = float(max_age_s)
        self._next_id = 1
        self._tracks: Dict[int, Tuple[float, float, float]] = {}  # tid -> (x, y, t)

    def assign(self, xy: Tuple[float, float], now: float) -> int:
        for tid in [k for k, v in self._tracks.items() if (now - v[2]) > self.max_age_s]:
            del self._tracks[tid]
        best_tid = -1
        best_d = self.max_dist_m
        for tid, (tx, ty, _) in self._tracks.items():
            d = math.hypot(xy[0] - tx, xy[1] - ty)
            if d < best_d:
                best_d = d
                best_tid = tid
        if best_tid < 0:
            best_tid = self._next_id
            self._next_id += 1
        self._tracks[best_tid] = (float(xy[0]), float(xy[1]), float(now))
        return best_tid


def create_detector(engine_or_model: str, device: Optional[str] = None) -> Any:
    """Instantiate TensorRT detector if .engine exists, else Ultralytics YOLOv8-Pose (.pt)."""
    p = pathlib.Path(engine_or_model)
    if p.suffix.lower() == ".engine" and p.exists():
        try:
            return TrtYoloV8Detector(str(p))
        except Exception:
            pass
    if p.exists():
        return UltralyticsYoloPoseDetector(str(p), device=device)
    # Try .pt sibling or default yolov8n-pose.pt
    pt_sib = p.with_suffix(".pt")
    if pt_sib.exists():
        return UltralyticsYoloPoseDetector(str(pt_sib), device=device)
    pose_default = p.parent / "yolov8n-pose.pt"
    if pose_default.exists():
        return UltralyticsYoloPoseDetector(str(pose_default), device=device)
    return UltralyticsYoloPoseDetector("yolov8n-pose.pt", device=device)


def process_rgbd_frame(
    *,
    seq: int,
    wall_t: float,
    bgr: np.ndarray,
    depth_u16: np.ndarray,
    intr: Tuple[float, float, float, float],
    depth_scale: float,
    pose_dets: Sequence[Tuple[float, float, float, float, float, Optional[np.ndarray]]],
    cam_extrinsic: Tuple[float, float, float, float],
    cam_tracker: _SimpleCamTracker,
    pose_history: PoseHistoryTracker,
    now_mono: Optional[float] = None,
) -> Dict[str, Any]:
    """Convert raw RGB-D + pose detections into UDP 9997 JSON payload."""
    t_now = float(wall_t) if now_mono is None else float(now_mono)
    cam_tx, cam_ty, _cam_tz, cam_yaw_deg = cam_extrinsic
    cam_yaw_rad = math.radians(cam_yaw_deg)
    dets: List[Dict[str, Any]] = []

    for x1, y1, x2, y2, conf, kp_xyc in pose_dets:
        p3d = backproject_person_3d(
            (x1, y1, x2, y2),
            depth_u16,
            intr,
            depth_scale=depth_scale,
            cam_tx=cam_tx,
            cam_ty=cam_ty,
            cam_yaw_rad=cam_yaw_rad,
        )
        if p3d is None:
            continue
        bx, by, rng, bearing = p3d
        tid = cam_tracker.assign((bx, by), t_now)
        sig = extract_torso_color_sig(bgr, (x1, y1, x2, y2))

        pose_feat = extract_person_pose_features(
            keypoints_xyc=kp_xyc,
            depth_u16=depth_u16,
            intrinsics=intr,
            depth_scale=depth_scale,
            cam_extrinsic=cam_extrinsic,
            bbox_xyxy=(x1, y1, x2, y2),
            history=pose_history,
            track_id=tid,
            now=t_now,
        )
        tz_val = 0.0
        if pose_feat.get("torso_xyz_base") is not None:
            tz_val = float(pose_feat["torso_xyz_base"][2])

        dets.append(
            {
                "cam_track_id": int(tid),
                "x": round(bx, 3),
                "y": round(by, 3),
                "z": round(tz_val, 3),
                "range_m": round(rng, 3),
                "bearing_rad": round(bearing, 4),
                "conf": round(conf, 3),
                "app": 0.0,
                "sig": sig,
                "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "torso_yaw_base_deg": pose_feat["torso_yaw_base_deg"],
                "pointing_active": bool(pose_feat["pointing_active"]),
                "pointing_yaw_base_deg": pose_feat["pointing_yaw_base_deg"],
                "vel_xy": pose_feat["vel_xy"],
                "posture_hint": pose_feat["posture_hint"],
            }
        )

    return {
        "seq": int(seq),
        "wall_t": float(wall_t),
        "dets": dets,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Unitree As2 head D435i/D455 YOLOv8-Pose 3D detector")
    ap.add_argument("--engine", default="/home/unitree/as2_follow/models/yolov8n-pose.pt")
    ap.add_argument("--shm", default="/dev/shm/as2_head_rgbd.bin")
    ap.add_argument("--color-format", choices=("auto", "bgr", "rgb"), default="auto")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-port", type=int, default=9997)
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--cam-tx", type=float, default=0.30)
    ap.add_argument("--cam-ty", type=float, default=0.0)
    ap.add_argument("--cam-tz", type=float, default=0.3048)
    ap.add_argument("--cam-yaw-deg", type=float, default=0.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--print", dest="print_mode", action="store_true")
    args = ap.parse_args(argv)

    running = True

    def _on_sig(_s: int, _f: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    detector = create_detector(args.engine, device=args.device)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cam_extrinsic = (float(args.cam_tx), float(args.cam_ty), float(args.cam_tz), float(args.cam_yaw_deg))
    cam_tracker = _SimpleCamTracker()
    pose_history = PoseHistoryTracker(vel_window_s=0.40, pointing_hold_s=0.35)

    last_seq = -1
    frame_cnt = 0

    print(
        f"[vision_person_node] ready model={args.engine} shm={args.shm} "
        f"color_format={args.color_format} -> udp://{args.udp_host}:{args.udp_port}",
        flush=True,
    )

    while running:
        frame = read_shm_frame(args.shm, color_format=args.color_format)
        if frame is None or frame[0] == last_seq:
            time.sleep(0.015)
            continue
        seq, wall_t, bgr, depth_u16, intr, depth_scale = frame
        last_seq = seq
        t0 = time.monotonic()

        if hasattr(detector, "detect_persons_pose"):
            pose_dets = detector.detect_persons_pose(bgr, conf_thresh=args.conf)
        else:
            boxes = detector.detect_persons(bgr, conf_thresh=args.conf)
            pose_dets = [(x1, y1, x2, y2, c, None) for (x1, y1, x2, y2, c) in boxes]

        pkt = process_rgbd_frame(
            seq=seq,
            wall_t=wall_t,
            bgr=bgr,
            depth_u16=depth_u16,
            intr=intr,
            depth_scale=depth_scale,
            pose_dets=pose_dets,
            cam_extrinsic=cam_extrinsic,
            cam_tracker=cam_tracker,
            pose_history=pose_history,
            now_mono=t0,
        )
        try:
            sock.sendto(json.dumps(pkt, separators=(",", ":")).encode("ascii"), (args.udp_host, args.udp_port))
        except OSError:
            pass

        frame_cnt += 1
        dets = pkt["dets"]
        if args.print_mode and (frame_cnt % 5 == 1 or dets):
            dt_ms = (time.monotonic() - t0) * 1000.0
            summary = " | ".join(
                f"({d['x']:.2f},{d['y']:.2f} r={d['range_m']:.2f}m b={math.degrees(d['bearing_rad']):+.1f}d "
                f"hint={d['posture_hint']} ptr={d['pointing_active']})"
                for d in dets[:3]
            )
            print(
                f"[vision seq={seq} {dt_ms:.1f}ms] n={len(dets)} {summary}",
                flush=True,
            )

    sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
