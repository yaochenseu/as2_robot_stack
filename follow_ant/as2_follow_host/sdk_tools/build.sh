#!/bin/bash
# Build host-side DDS tools under /home/unitree/as2_follow/sdk_tools/ against sdk_fresh.
set -e

SDK=/home/unitree/sdk_fresh
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$DIR/bin"
mkdir -p "$BIN"

CXXFLAGS="-O2 -std=c++17"
INCLUDES="-I$SDK/include -I$SDK/include/ddscxx"
LIBS="-L$SDK/lib -lunitree_sdk2 -lddscxx -lddsc -lpthread -Wl,-rpath,$SDK/lib"

for src in read_uwb sensor_bridge; do
    if [ -f "$DIR/$src.cpp" ]; then
        echo "[build] $src"
        g++ $CXXFLAGS "$DIR/$src.cpp" $INCLUDES $LIBS -o "$BIN/$src"
    fi
done

if [ -f "$DIR/d435_grabber.cpp" ]; then
    echo "[build] d435_grabber"
    g++ $CXXFLAGS "$DIR/d435_grabber.cpp" -I/usr/local/include -L/usr/local/lib -L/usr/lib/aarch64-linux-gnu -lrealsense2 -lpthread -Wl,-rpath,/usr/local/lib -o "$BIN/d435_grabber"
fi

echo "[build] done -> $BIN"
