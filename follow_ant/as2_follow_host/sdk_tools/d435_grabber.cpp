// Lightweight RealSense D435i/D455 RGB-D grabber for Unitree As2 head camera.
// Exclusively binds to a target serial number (default head D455: 263122303545),
// aligns Depth to Color, and publishes atomic frames into /dev/shm/as2_head_rgbd.bin
// for zero-ROS2 Python TensorRT person detection.

#include <librealsense2/rs.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_running{true};
void on_signal(int) { g_running.store(false); }

#pragma pack(push, 1)
struct ShmHeader {
    uint32_t magic;       // 0x52474244 ('RGBD')
    uint32_t version;     // 1
    uint64_t seq;         // monotonic frame counter
    double wall_t;        // host wall time (seconds)
    uint32_t width;
    uint32_t height;
    float fx;
    float fy;
    float cx;
    float cy;
    float depth_scale;    // meters per uint16 unit (typically 0.001)
};
#pragma pack(pop)

double wall_now_s() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::string serial = "263122303545";
    std::string shm_path = "/dev/shm/as2_head_rgbd.bin";
    int width = 640;
    int height = 480;
    int fps = 15;
    bool print_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--serial" && i + 1 < argc) {
            serial = argv[++i];
        } else if (a == "--shm" && i + 1 < argc) {
            shm_path = argv[++i];
        } else if (a == "--width" && i + 1 < argc) {
            width = std::atoi(argv[++i]);
        } else if (a == "--height" && i + 1 < argc) {
            height = std::atoi(argv[++i]);
        } else if (a == "--fps" && i + 1 < argc) {
            fps = std::atoi(argv[++i]);
        } else if (a == "--print") {
            print_mode = true;
        }
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    rs2::pipeline pipe;
    rs2::config cfg;
    if (!serial.empty()) {
        cfg.enable_device(serial);
    }
    cfg.enable_stream(RS2_STREAM_COLOR, width, height, RS2_FORMAT_BGR8, fps);
    cfg.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, fps);

    rs2::pipeline_profile profile;
    try {
        profile = pipe.start(cfg);
    } catch (const rs2::error& e) {
        std::cerr << "[d435_grabber] failed to start serial=" << serial
                  << " (" << width << "x" << height << "@" << fps << "): " << e.what() << std::endl;
        return 1;
    }

    auto dev = profile.get_device();
    auto depth_sensor = dev.first<rs2::depth_sensor>();
    float depth_scale = depth_sensor ? depth_sensor.get_depth_scale() : 0.001f;

    auto color_stream = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
    rs2_intrinsics intr = color_stream.get_intrinsics();

    rs2::align align_to_color(RS2_STREAM_COLOR);
    std::string tmp_path = shm_path + ".tmp";

    std::cout << "[d435_grabber] started serial=" << serial
              << " " << intr.width << "x" << intr.height << "@" << fps
              << " fx=" << intr.fx << " fy=" << intr.fy
              << " cx=" << intr.ppx << " cy=" << intr.ppy
              << " scale=" << depth_scale << std::endl;

    uint64_t seq = 0;
    while (g_running.load()) {
        rs2::frameset frames;
        try {
            frames = pipe.wait_for_frames(2000);
        } catch (const rs2::error& e) {
            std::cerr << "[d435_grabber] wait_for_frames warning: " << e.what() << std::endl;
            continue;
        }

        rs2::frameset aligned = align_to_color.process(frames);
        rs2::video_frame color = aligned.get_color_frame();
        rs2::depth_frame depth = aligned.get_depth_frame();
        if (!color || !depth) {
            continue;
        }

        const uint32_t w = static_cast<uint32_t>(color.get_width());
        const uint32_t h = static_cast<uint32_t>(color.get_height());
        const size_t color_bytes = static_cast<size_t>(w) * h * 3;
        const size_t depth_bytes = static_cast<size_t>(w) * h * sizeof(uint16_t);

        ShmHeader hdr{};
        hdr.magic = 0x52474244u;
        hdr.version = 1u;
        hdr.seq = ++seq;
        hdr.wall_t = wall_now_s();
        hdr.width = w;
        hdr.height = h;
        hdr.fx = intr.fx;
        hdr.fy = intr.fy;
        hdr.cx = intr.ppx;
        hdr.cy = intr.ppy;
        hdr.depth_scale = depth_scale;

        FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        if (fp) {
            std::fwrite(&hdr, sizeof(hdr), 1, fp);
            std::fwrite(color.get_data(), 1, color_bytes, fp);
            std::fwrite(depth.get_data(), 1, depth_bytes, fp);
            std::fclose(fp);
            std::rename(tmp_path.c_str(), shm_path.c_str());
        }

        if (print_mode && (seq % 10 == 1)) {
            const uint16_t* dptr = reinterpret_cast<const uint16_t*>(depth.get_data());
            uint16_t mid = dptr[(h / 2) * w + (w / 2)];
            std::printf("[d435_grabber] seq=%lu %ux%u center_depth=%.3fm\n",
                        static_cast<unsigned long>(seq), w, h, mid * depth_scale);
            std::fflush(stdout);
        }
    }

    try {
        pipe.stop();
    } catch (...) {
    }
    return 0;
}
