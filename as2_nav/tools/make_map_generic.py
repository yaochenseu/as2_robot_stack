#!/usr/bin/env python3
"""从任意 PCD 生成 HMI 俯视底图 + 元数据（make_map.py 的参数化版本，按楼层/新地图使用）。

用法：
  python3 make_map_generic.py --pcd <map.pcd> --out-dir <目录> \
      [--zmin 0.30] [--zmax 1.20] [--res 0.02] [--margin 0.3] \
      [--x0 .. --x1 .. --y0 .. --y1 ..]   # 不给范围则按点云 bbox 自动算

输出：<out-dir>/map.png + <out-dir>/map_meta.json（与 HMI 的 /map.png、/map_meta.json 格式一致）
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def read_pcd_xyz(path):
    f = open(path, 'rb')
    hdr = b''
    while True:
        line = f.readline()
        hdr += line
        if line.strip().startswith(b'DATA'):
            break
    txt = hdr.decode('ascii', errors='ignore')
    fields = [l.split()[1:] for l in txt.split('\n') if l.startswith('FIELDS')][0]
    sizes = [int(v) for v in [l.split()[1:] for l in txt.split('\n') if l.startswith('SIZE')][0]]
    types = [l.split()[1:] for l in txt.split('\n') if l.startswith('TYPE')][0]
    counts = [int(v) for v in [l.split()[1:] for l in txt.split('\n') if l.startswith('COUNT')][0]]
    n = int([l for l in txt.split('\n') if l.startswith('POINTS')][0].split()[1])
    # 只支持 ascii/binary 的 PCD，按字段偏移解析 x/y/z（float32）
    if 'binary' not in txt.split('\n')[-2].lower():
        arr = np.loadtxt(f, dtype=np.float32, ndmin=2)
        idx = [fields.index(k) for k in ('x', 'y', 'z')]
        return arr[:, idx]
    dtype = []
    for name, sz, tp, cnt in zip(fields, sizes, types, counts):
        if tp == 'F' and sz == 4:
            base = '<f4'
        elif tp == 'F' and sz == 8:
            base = '<f8'
        elif tp == 'U' and sz == 4:
            base = '<u4'
        elif tp == 'U' and sz == 2:
            base = '<u2'
        elif tp == 'U' and sz == 1:
            base = '<u1'
        elif tp == 'I' and sz == 4:
            base = '<i4'
        elif tp == 'I' and sz == 2:
            base = '<i2'
        elif tp == 'I' and sz == 1:
            base = '<i1'
        else:
            raise ValueError('unsupported pcd field type: %s %s' % (tp, sz))
        dtype.append((name, base, cnt))
    arr = np.frombuffer(f.read(n * np.dtype(dtype).itemsize), dtype=np.dtype(dtype))
    return np.stack([arr['x'], arr['y'], arr['z']], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcd', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--zmin', type=float, default=0.30)
    ap.add_argument('--zmax', type=float, default=1.20)
    ap.add_argument('--res', type=float, default=0.02)
    ap.add_argument('--margin', type=float, default=0.3)
    ap.add_argument('--x0', type=float, default=None)
    ap.add_argument('--x1', type=float, default=None)
    ap.add_argument('--y0', type=float, default=None)
    ap.add_argument('--y1', type=float, default=None)
    ap.add_argument('--min-count', type=int, default=2)
    args = ap.parse_args()

    xyz = read_pcd_xyz(args.pcd)
    m = (xyz[:, 2] > args.zmin) & (xyz[:, 2] < args.zmax)
    x, y = xyz[m, 0], xyz[m, 1]
    if len(x) == 0:
        raise SystemExit('no points in z band [%s, %s]' % (args.zmin, args.zmax))

    eps = args.margin
    x0 = args.x0 if args.x0 is not None else float(np.floor(x.min() / eps) * eps - eps)
    x1 = args.x1 if args.x1 is not None else float(np.ceil(x.max() / eps) * eps + eps)
    y0 = args.y0 if args.y0 is not None else float(np.floor(y.min() / eps) * eps - eps)
    y1 = args.y1 if args.y1 is not None else float(np.ceil(y.max() / eps) * eps + eps)
    w = int(np.ceil((x1 - x0) / args.res))
    h = int(np.ceil((y1 - y0) / args.res))
    ix = np.clip(((x - x0) / args.res).astype(np.int32), 0, w - 1)
    iy = np.clip(((y - y0) / args.res).astype(np.int32), 0, h - 1)
    grid = np.zeros((h, w), dtype=np.int32)
    np.add.at(grid, (iy, ix), 1)
    occ = grid >= args.min_count

    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[grid == 1] = (90, 140, 200, 60)
    img[occ] = (90, 160, 230, 170)
    os.makedirs(args.out_dir, exist_ok=True)
    Image.fromarray(img[::-1], 'RGBA').save(os.path.join(args.out_dir, 'map.png'))
    meta = {'resolution': args.res, 'width': w, 'height': h,
            'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
            'zmin': args.zmin, 'zmax': args.zmax}
    json.dump(meta, open(os.path.join(args.out_dir, 'map_meta.json'), 'w'), indent=2)
    print('map.png %d x %d, occupied cells: %d, bbox x[%.2f,%.2f] y[%.2f,%.2f]'
          % (w, h, int(occ.sum()), x0, x1, y0, y1))


if __name__ == '__main__':
    main()
