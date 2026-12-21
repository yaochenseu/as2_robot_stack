"""Zero-copy SHM RGB-D reader/writer compatible with dog's C++ d435_grabber.cpp.

Binary layout (#pragma pack(push, 1)):
  struct ShmHeader {
      uint32_t magic;    // 0x52474244 ('RGBD')
      uint32_t version;  // 1
      uint64_t seq;      // monotonically increasing sequence number
      double   wall_t;   // wall-clock timestamp (seconds)
      uint32_t width;    // 640
      uint32_t height;   // 480
      float    fx, fy, cx, cy;
  }; // 48 bytes total (wait: 4+4+8+8+4+4+16 = 48 bytes)
  uint8_t  rgb[width * height * 3];      // 921,600 bytes (RGB888)
  uint16_t depth_mm[width * height];     // 614,400 bytes (aligned uint16 mm)
Total for 640x480 = 1,536,048 bytes (d435_grabber adds 4-byte padding or exact packed 48B;
we verify both exact header size 48B and handle 52B if detected).
"""

from __future__ import annotations

import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHM_MAGIC = 0x52474244  # 'RGBD'
SHM_VERSION = 1
HEADER_FMT = "<IIQdIIffff"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 48 bytes

DEFAULT_HEAD_SHM = "/dev/shm/as2_head_rgbd.bin"
DEFAULT_WRIST_SHM = "/dev/shm/as2_wrist_rgbd.bin"


@dataclass(frozen=True)
class RGBDFrame:
    camera: str
    seq: int
    wall_t: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    rgb: np.ndarray        # (H, W, 3) uint8 RGB
    depth_mm: np.ndarray   # (H, W) uint16 millimeters


class ShmRGBDWriter:
    """Atomic-like SHM RGB-D writer with odd/even seq tear guard (also readable by double-seq check)."""

    def __init__(self, path: str, width: int = 640, height: int = 480) -> None:
        self.path = Path(path)
        self.width = int(width)
        self.height = int(height)
        self.rgb_bytes = self.width * self.height * 3
        self.depth_bytes = self.width * self.height * 2
        self.total_size = HEADER_SIZE + self.rgb_bytes + self.depth_bytes
        self.seq = 0
        self._fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o666)
        os.ftruncate(self._fd, self.total_size)
        self._mm = mmap.mmap(self._fd, self.total_size)

    def write(
        self,
        rgb: np.ndarray,
        depth_mm: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        wall_t: float | None = None,
    ) -> int:
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Expected rgb ({self.height},{self.width},3) uint8, got {rgb.shape} {rgb.dtype}")
        if depth_mm.shape != (self.height, self.width) or depth_mm.dtype != np.uint16:
            raise ValueError(f"Expected depth_mm ({self.height},{self.width}) uint16, got {depth_mm.shape} {depth_mm.dtype}")
        t_now = time.time() if wall_t is None else float(wall_t)
        # Write sentinel seq=0 before payloads so concurrent readers reject mid-write frames,
        # then write full header with incremented seq after payloads.
        self._mm[8:16] = struct.pack("<Q", 0)
        self.seq += 1
        off_rgb = HEADER_SIZE
        off_depth = off_rgb + self.rgb_bytes
        self._mm[off_rgb:off_depth] = np.ascontiguousarray(rgb).tobytes()
        self._mm[off_depth : off_depth + self.depth_bytes] = np.ascontiguousarray(depth_mm).tobytes()
        hdr = struct.pack(
            HEADER_FMT,
            SHM_MAGIC,
            SHM_VERSION,
            self.seq,
            t_now,
            self.width,
            self.height,
            float(fx),
            float(fy),
            float(cx),
            float(cy),
        )
        self._mm[0:HEADER_SIZE] = hdr
        return self.seq

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None


class ShmRGBDReader:
    """Zero-copy mmap reader for /dev/shm/as2_{head,wrist}_rgbd.bin with tear-free double-seq check."""

    def __init__(self, path: str, camera_name: str = "head") -> None:
        self.path = Path(path)
        self.camera_name = camera_name
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._size: int = 0

    def _ensure_open(self) -> bool:
        if self._mm is not None:
            return True
        if not self.path.exists():
            return False
        size = self.path.stat().st_size
        if size < HEADER_SIZE + 64:
            return False
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, size, access=mmap.ACCESS_READ)
        self._size = size
        return True

    def read(self, retries: int = 3) -> RGBDFrame | None:
        if not self._ensure_open():
            return None
        assert self._mm is not None
        for _ in range(retries):
            hdr1 = self._mm[0:HEADER_SIZE]
            magic, ver, seq1, wall_t, w, h, fx, fy, cx, cy = struct.unpack(HEADER_FMT, hdr1)
            if magic != SHM_MAGIC or ver != SHM_VERSION or seq1 == 0 or w == 0 or h == 0:
                time.sleep(0.002)
                continue
            rgb_bytes = w * h * 3
            depth_bytes = w * h * 2
            # Auto-detect 48B packed vs 52B aligned header (real d435_grabber may be 1,536,052B)
            payload_offset = HEADER_SIZE
            if self._size == HEADER_SIZE + 4 + rgb_bytes + depth_bytes:
                payload_offset = HEADER_SIZE + 4
            if payload_offset + rgb_bytes + depth_bytes > self._size:
                return None
            rgb_buf = self._mm[payload_offset : payload_offset + rgb_bytes]
            depth_buf = self._mm[payload_offset + rgb_bytes : payload_offset + rgb_bytes + depth_bytes]
            hdr2 = self._mm[0:HEADER_SIZE]
            _, _, seq2, _, _, _, _, _, _, _ = struct.unpack(HEADER_FMT, hdr2)
            if seq1 != seq2:
                time.sleep(0.001)
                continue
            rgb = np.frombuffer(rgb_buf, dtype=np.uint8).reshape((h, w, 3)).copy()
            depth_mm = np.frombuffer(depth_buf, dtype=np.uint16).reshape((h, w)).copy()
            return RGBDFrame(
                camera=self.camera_name,
                seq=seq1,
                wall_t=wall_t,
                width=w,
                height=h,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                rgb=rgb,
                depth_mm=depth_mm,
            )
        return None

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
