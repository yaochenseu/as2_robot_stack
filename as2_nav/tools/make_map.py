#!/usr/bin/env python3
"""从 PCD 生成俯视 2D 占位 PNG + 元数据（只取障碍高度带，避免地面/天花板糊满）。"""
import numpy as np, json, os
from PIL import Image

PCD = '/home/unitree/ros2_ws/as2_nav/data/maps/as2_map_sor_full.pcd'
OUT_DIR = '/home/unitree/ros2_ws/as2_nav/data'
RES = 0.02
ZMIN, ZMAX = 0.30, 1.20   # 只看离地障碍，排除地面(-0.35)和天花板(2.5)
MIN_COUNT = 2

f = open(PCD, 'rb'); hdr = b''
while True:
    line = f.readline(); hdr += line
    if line.strip().startswith(b'DATA'): break
n = int([l for l in hdr.split(b'\n') if l.startswith(b'POINTS')][0].split()[1])
d = np.fromfile(f, dtype=np.float32, count=n*4).reshape(n,4)
x, y, z = d[:,0], d[:,1], d[:,2]
m = (z > ZMIN) & (z < ZMAX)
x, y = x[m], y[m]

x0, x1 = -2.6, 6.3
y0, y1 = -1.0, 8.7
w = int(np.ceil((x1-x0)/RES)); h = int(np.ceil((y1-y0)/RES))
ix = np.clip(((x-x0)/RES).astype(np.int32), 0, w-1)
iy = np.clip(((y-y0)/RES).astype(np.int32), 0, h-1)
grid = np.zeros((h, w), dtype=np.int32)
np.add.at(grid, (iy, ix), 1)

occ = grid >= MIN_COUNT
img = np.zeros((h, w, 4), dtype=np.uint8)     # 透明背景
img[grid == 1] = (90, 140, 200, 60)           # 稀疏点：淡蓝
img[occ] = (90, 160, 230, 170)                # 障碍：亮蓝
# 翻转 y，让图像行 0 对应 y1
Image.fromarray(img[::-1], 'RGBA').save(os.path.join(OUT_DIR, 'map.png'))

meta = {
    'resolution': RES, 'width': w, 'height': h,
    'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
    'zmin': ZMIN, 'zmax': ZMAX,
}
json.dump(meta, open(os.path.join(OUT_DIR, 'map_meta.json'), 'w'), indent=2)
print('map.png', w, 'x', h, 'occupied cells:', int(occ.sum()))
