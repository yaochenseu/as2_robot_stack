// Unitree As2 host-side native DDS bridge for active accompaniment.
// Subscribes on "eth10" via /home/unitree/sdk_fresh to:
//   - rt/utlidar/cloud_livox_mid360 (Hesai JT128 PointCloud2)
//   - rt/uwbstate                   (2 Hz UWB Tag State)
//   - rt/sportmodestate             (As2 gait/mode/pose/velocity)
//
// Transforms point cloud into leveled base_link frame using the measured
// static extrinsic, filters self-body blind zone (r < 0.45 m), builds a
// 12 m x 12 m @ 0.10 m 2D occupancy bitmap, clusters candidate pedestrians,
// and streams compact 10 Hz JSON packets to localhost UDP (default 9996).
//
// TODO(Stage 1 on dog): Verify exact PointCloud2_ field/accessor names against
// /home/unitree/sdk_fresh/include/unitree/idl/ros2/PointCloud2_.hpp during compilation on dog.

#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/go2/UwbState_.hpp>
#include <unitree/idl/ros2/PointCloud2_.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace unitree::robot;
using sensor_msgs::msg::dds_::PointCloud2_;
using unitree_go::msg::dds_::SportModeState_;
using unitree_go::msg::dds_::UwbState_;

namespace {

std::atomic<bool> g_running{true};
void on_signal(int) { g_running.store(false); }

// Measured static extrinsic: base_link <- hesai_lidar
constexpr double T_LIDAR_TO_BASE[3] = {0.283, 0.0, 0.078};
constexpr double Q_LIDAR_TO_BASE_XYZW[4] = {0.508508, 0.555133, 0.444604, 0.485360};

// Robot-centric 2D occupancy grid: [-6.0, +6.0] m at 0.10 m resolution
constexpr double GRID_MIN_M = -6.0;
constexpr double GRID_RES_M = 0.10;
constexpr int GRID_N = 120;
constexpr int MIN_CELL_PTS = 2;

struct Rotation3 {
    double m[3][3];
};

Rotation3 make_rot_from_xyzw(const double q[4]) {
    const double n = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    const double qx = q[0] / n, qy = q[1] / n, qz = q[2] / n, qw = q[3] / n;
    Rotation3 r{};
    r.m[0][0] = 1.0 - 2.0 * (qy * qy + qz * qz);
    r.m[0][1] = 2.0 * (qx * qy - qz * qw);
    r.m[0][2] = 2.0 * (qx * qz + qy * qw);
    r.m[1][0] = 2.0 * (qx * qy + qz * qw);
    r.m[1][1] = 1.0 - 2.0 * (qx * qx + qz * qz);
    r.m[1][2] = 2.0 * (qy * qz - qx * qw);
    r.m[2][0] = 2.0 * (qx * qz - qy * qw);
    r.m[2][1] = 2.0 * (qy * qz + qx * qw);
    r.m[2][2] = 1.0 - 2.0 * (qx * qx + qy * qy);
    return r;
}

struct RobotSnapshot {
    uint8_t mode = 0;
    uint8_t gait = 0;
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double wz = 0.0;
    double host_rx_s = 0.0;
};

struct UwbSnapshot {
    bool valid = false;
    uint8_t joy_mode = 0;
    double dist_m = 0.0;
    double raw_yaw_rad = 0.0;
    uint8_t buttons = 0;
    uint64_t seq = 0;
    double host_rx_s = 0.0;
};

struct PedCluster {
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
    int n_pts = 0;
};

float read_f32(const uint8_t* ptr, uint32_t offset, bool is_bigendian) {
    float val = 0.0f;
    if (!is_bigendian) {
        std::memcpy(&val, ptr + offset, sizeof(float));
    } else {
        uint8_t buf[4] = {ptr[offset + 3], ptr[offset + 2], ptr[offset + 1], ptr[offset + 0]};
        std::memcpy(&val, buf, sizeof(float));
    }
    return val;
}

double steady_now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::string iface = "eth10";
    std::string udp_host = "127.0.0.1";
    int udp_port = 9996;
    bool print_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--print") {
            print_mode = true;
        } else if (a == "--udp-port" && i + 1 < argc) {
            udp_port = std::atoi(argv[++i]);
        } else if (a == "--udp-host" && i + 1 < argc) {
            udp_host = argv[++i];
        } else if (a == "--iface" && i + 1 < argc) {
            iface = argv[++i];
        }
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    int sock = ::socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in dst_addr{};
    dst_addr.sin_family = AF_INET;
    dst_addr.sin_port = htons(static_cast<uint16_t>(udp_port));
    ::inet_pton(AF_INET, udp_host.c_str(), &dst_addr.sin_addr);

    const Rotation3 R_bl = make_rot_from_xyzw(Q_LIDAR_TO_BASE_XYZW);

    std::mutex mtx;
    RobotSnapshot latest_robot;
    UwbSnapshot latest_uwb;
    uint64_t last_sent_uwb_seq = 0;

    ChannelFactory::Instance()->Init(0, iface.c_str());

    ChannelSubscriber<SportModeState_> sub_sport("rt/sportmodestate");
    sub_sport.InitChannel([&](const void* data) {
        if (!data) return;
        const auto* s = static_cast<const SportModeState_*>(data);
        std::lock_guard<std::mutex> lk(mtx);
        latest_robot.mode = s->mode();
        latest_robot.gait = s->gait_type();
        latest_robot.x = s->position()[0];
        latest_robot.y = s->position()[1];
        latest_robot.yaw = s->imu_state().rpy()[2];
        latest_robot.vx = s->velocity()[0];
        latest_robot.vy = s->velocity()[1];
        latest_robot.wz = s->yaw_speed();
        latest_robot.host_rx_s = steady_now_s();
    }, 10);

    ChannelSubscriber<UwbState_> sub_uwb("rt/uwbstate");
    sub_uwb.InitChannel([&](const void* data) {
        if (!data) return;
        const auto* u = static_cast<const UwbState_*>(data);
        std::lock_guard<std::mutex> lk(mtx);
        latest_uwb.joy_mode = u->joy_mode();
        latest_uwb.valid = (u->joy_mode() != 0 && u->distance_est() > 0.05f);
        latest_uwb.dist_m = u->distance_est();
        latest_uwb.raw_yaw_rad = u->yaw_est();
        latest_uwb.buttons = u->buttons();
        latest_uwb.seq += 1;
        latest_uwb.host_rx_s = steady_now_s();
    }, 10);

    std::atomic<uint64_t> cloud_count{0};

    ChannelSubscriber<PointCloud2_> sub_cloud("rt/utlidar/cloud_livox_mid360");
    sub_cloud.InitChannel([&](const void* data) {
        if (!data) return;
        const auto* pc = static_cast<const PointCloud2_*>(data);

        uint32_t off_x = 0, off_y = 4, off_z = 8;
        bool has_xyz = false;
        int found_cnt = 0;
        for (const auto& f : pc->fields()) {
            if (f.name() == "x") { off_x = f.offset(); ++found_cnt; }
            else if (f.name() == "y") { off_y = f.offset(); ++found_cnt; }
            else if (f.name() == "z") { off_z = f.offset(); ++found_cnt; }
        }
        has_xyz = (found_cnt == 3) && (pc->point_step() >= 12);
        if (!has_xyz || pc->data().empty()) return;

        const double t_lidar = static_cast<double>(pc->header().stamp().sec()) +
                               static_cast<double>(pc->header().stamp().nanosec()) * 1e-9;
        const uint32_t step = pc->point_step();
        const uint32_t n_pts = static_cast<uint32_t>(pc->data().size() / step);
        const uint8_t* raw = pc->data().data();
        const bool big = pc->is_bigendian();

        std::vector<uint16_t> cell_counts(GRID_N * GRID_N, 0);
        std::vector<double> cell_sum_x(GRID_N * GRID_N, 0.0);
        std::vector<double> cell_sum_y(GRID_N * GRID_N, 0.0);
        std::vector<double> cell_min_z(GRID_N * GRID_N, 10.0);
        std::vector<double> cell_max_z(GRID_N * GRID_N, -10.0);

        for (uint32_t i = 0; i < n_pts; ++i) {
            const uint32_t base_off = i * step;
            const float lx = read_f32(raw, base_off + off_x, big);
            const float ly = read_f32(raw, base_off + off_y, big);
            const float lz = read_f32(raw, base_off + off_z, big);
            if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz)) continue;

            const double bx = R_bl.m[0][0] * lx + R_bl.m[0][1] * ly + R_bl.m[0][2] * lz + T_LIDAR_TO_BASE[0];
            const double by = R_bl.m[1][0] * lx + R_bl.m[1][1] * ly + R_bl.m[1][2] * lz + T_LIDAR_TO_BASE[1];
            const double bz = R_bl.m[2][0] * lx + R_bl.m[2][1] * ly + R_bl.m[2][2] * lz + T_LIDAR_TO_BASE[2];

            // Self-body blind-zone filter and pedestrian/obstacle height slice
            const double r_xy = std::hypot(bx, by);
            if (r_xy < 0.45 || r_xy > 8.0) continue;
            if (bz < 0.12 || bz > 1.85) continue;

            const int ix = static_cast<int>(std::floor((bx - GRID_MIN_M) / GRID_RES_M));
            const int iy = static_cast<int>(std::floor((by - GRID_MIN_M) / GRID_RES_M));
            if (ix < 0 || ix >= GRID_N || iy < 0 || iy >= GRID_N) continue;
            const int idx = iy * GRID_N + ix;
            cell_counts[idx] += 1;
            cell_sum_x[idx] += bx;
            cell_sum_y[idx] += by;
            if (bz < cell_min_z[idx]) cell_min_z[idx] = bz;
            if (bz > cell_max_z[idx]) cell_max_z[idx] = bz;
        }

        // Occupied bitmap + 8-connected pedestrian candidate clustering
        std::vector<uint8_t> occ(GRID_N * GRID_N, 0);
        std::vector<int> occ_indices;
        occ_indices.reserve(512);
        for (int idx = 0; idx < GRID_N * GRID_N; ++idx) {
            if (cell_counts[idx] >= MIN_CELL_PTS) {
                occ[idx] = 1;
                occ_indices.push_back(idx);
            }
        }

        std::vector<uint8_t> visited(GRID_N * GRID_N, 0);
        std::vector<PedCluster> clusters;
        std::queue<int> q;
        for (int seed_idx : occ_indices) {
            if (visited[seed_idx]) continue;
            visited[seed_idx] = 1;
            q.push(seed_idx);

            int total_pts = 0;
            double sx = 0.0, sy = 0.0;
            double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9;
            double min_z = 1e9, max_z = -1e9;

            while (!q.empty()) {
                const int cur = q.front();
                q.pop();
                const int cnt = cell_counts[cur];
                total_pts += cnt;
                sx += cell_sum_x[cur];
                sy += cell_sum_y[cur];
                const int cx_i = cur % GRID_N;
                const int cy_i = cur / GRID_N;
                const double x0 = GRID_MIN_M + cx_i * GRID_RES_M;
                const double y0 = GRID_MIN_M + cy_i * GRID_RES_M;
                min_x = std::min(min_x, x0);
                max_x = std::max(max_x, x0 + GRID_RES_M);
                min_y = std::min(min_y, y0);
                max_y = std::max(max_y, y0 + GRID_RES_M);
                min_z = std::min(min_z, cell_min_z[cur]);
                max_z = std::max(max_z, cell_max_z[cur]);

                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = cx_i + dx;
                        const int ny = cy_i + dy;
                        if (nx < 0 || nx >= GRID_N || ny < 0 || ny >= GRID_N) continue;
                        const int nb = ny * GRID_N + nx;
                        if (occ[nb] && !visited[nb]) {
                            visited[nb] = 1;
                            q.push(nb);
                        }
                    }
                }
            }

            const double width = std::hypot(max_x - min_x, max_y - min_y);
            const double height = max_z - min_z;
            if (total_pts >= 10 && width >= 0.15 && width <= 1.15 && height >= 0.20) {
                PedCluster cl;
                cl.x = sx / total_pts;
                cl.y = sy / total_pts;
                cl.w = width;
                cl.h = height;
                cl.n_pts = total_pts;
                clusters.push_back(cl);
            }
        }

        RobotSnapshot r_snap;
        UwbSnapshot u_snap;
        bool u_is_new = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            r_snap = latest_robot;
            u_snap = latest_uwb;
            if (u_snap.seq != last_sent_uwb_seq && u_snap.seq > 0) {
                u_is_new = true;
                last_sent_uwb_seq = u_snap.seq;
            }
        }

        std::ostringstream oss;
        oss.setf(std::ios::fixed);
        oss.precision(4);
        oss << "{\"t_lidar\":" << t_lidar
            << ",\"seq\":" << (++cloud_count)
            << ",\"robot\":{\"mode\":" << static_cast<int>(r_snap.mode)
            << ",\"gait\":" << static_cast<int>(r_snap.gait)
            << ",\"x\":" << r_snap.x
            << ",\"y\":" << r_snap.y
            << ",\"yaw\":" << r_snap.yaw
            << ",\"vx\":" << r_snap.vx
            << ",\"vy\":" << r_snap.vy
            << ",\"wz\":" << r_snap.wz << "}"
            << ",\"uwb\":{\"valid\":" << (u_snap.valid ? "true" : "false")
            << ",\"joy_mode\":" << static_cast<int>(u_snap.joy_mode)
            << ",\"dist\":" << u_snap.dist_m
            << ",\"raw_yaw\":" << u_snap.raw_yaw_rad
            << ",\"is_new\":" << (u_is_new ? "true" : "false")
            << ",\"buttons\":" << static_cast<int>(u_snap.buttons) << "}"
            << ",\"clusters\":[";
        for (size_t i = 0; i < clusters.size(); ++i) {
            if (i > 0) oss << ',';
            oss << "{\"x\":" << clusters[i].x
                << ",\"y\":" << clusters[i].y
                << ",\"w\":" << clusters[i].w
                << ",\"h\":" << clusters[i].h
                << ",\"n\":" << clusters[i].n_pts << '}';
        }
        oss << "],\"grid\":{\"min\":" << GRID_MIN_M
            << ",\"res\":" << GRID_RES_M
            << ",\"n\":" << GRID_N
            << ",\"occ_idx\":[";
        // Downsample occupancy cells softly only if packet would approach UDP MTU limit
        const size_t step_occ = (occ_indices.size() > 900) ? (occ_indices.size() / 900 + 1) : 1;
        bool first_occ = true;
        for (size_t i = 0; i < occ_indices.size(); i += step_occ) {
            if (!first_occ) oss << ',';
            first_occ = false;
            oss << occ_indices[i];
        }
        oss << "]}}\n";

        const std::string payload = oss.str();
        if (sock >= 0) {
            ::sendto(sock, payload.data(), payload.size(), 0,
                     reinterpret_cast<const sockaddr*>(&dst_addr), sizeof(dst_addr));
        }

        if (print_mode) {
            std::printf("[t=%.2fs #%llu] mode=%u uwb=(%d, d=%.2fm, yaw=%.2frad) occ=%zu clusters=%zu",
                        t_lidar, static_cast<unsigned long long>(cloud_count.load()),
                        static_cast<unsigned>(r_snap.mode),
                        u_snap.valid ? 1 : 0, u_snap.dist_m, u_snap.raw_yaw_rad,
                        occ_indices.size(), clusters.size());
            for (size_t i = 0; i < std::min<size_t>(clusters.size(), 3); ++i) {
                std::printf(" | c%zu=(%.2f,%.2f,n=%d)", i, clusters[i].x, clusters[i].y, clusters[i].n_pts);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    }, 10);

    while (g_running.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (sock >= 0) ::close(sock);
    return 0;
}
