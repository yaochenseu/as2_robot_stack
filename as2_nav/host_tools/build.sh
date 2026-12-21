#!/bin/bash
# 编译宿主机工具（需要 /home/unitree/sdk_fresh）
set -e
SDK=/home/unitree/sdk_fresh
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$DIR/bin"
mkdir -p "$BIN"
FLAGS="-O2 -std=c++17 -I$SDK/include -I$SDK/include/ddscxx -L$SDK/lib -lunitree_sdk2 -lddscxx -lddsc -lpthread -Wl,-rpath,$SDK/lib"
for src in sport_raw_bridge sport_req read_state read_resp; do
  echo "build $src"
  g++ $FLAGS "$DIR/$src.cpp" -o "$BIN/$src"
done
echo "输出目录: $BIN"
