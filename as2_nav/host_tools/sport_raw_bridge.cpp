// UDP 速度指令 -> 原生 DDS rt/api/sport/request（20Hz，超时归零）
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/internal/internal_idl_decl/Request_.hpp>
#include <unitree/robot/internal/internal_idl_decl/Response_.hpp>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <unistd.h>
#include <csignal>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <thread>
#include <atomic>
#include <cstdio>

using namespace unitree::robot;
static std::atomic<bool> g_run{true};
static std::atomic<int> g_ok{0}, g_err{0};
static void on_sig(int) { g_run = false; }

static void onResp(const void* data) {
    auto* r = static_cast<const unitree_api::msg::dds_::Response_*>(data);
    int code = r->header().status().code();
    if (code == 0) g_ok++; else g_err++;
}

int main() {
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(9998);
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    bind(fd, (sockaddr*)&addr, sizeof(addr));
    fcntl(fd, F_SETFL, O_NONBLOCK);

    ChannelFactory::Instance()->Init(0, "eth10");
    ChannelPublisher<unitree_api::msg::dds_::Request_> pub("rt/api/sport/request");
    pub.InitChannel();
    ChannelSubscriber<unitree_api::msg::dds_::Response_> sub("rt/api/sport/response", onResp, 10);
    sub.InitChannel();
    std::cout << "sport_raw_bridge ready (raw DDS)" << std::endl;

    float vx = 0, vy = 0, wz = 0; bool estop = false;
    auto last = std::chrono::steady_clock::now();
    int64_t seq = 0; int tick = 0;
    while (g_run) {
        struct { float vx, vy, wz; bool estop; } cmd;
        while (recv(fd, &cmd, sizeof(cmd), 0) == (ssize_t)sizeof(cmd)) {
            vx = cmd.vx; vy = cmd.vy; wz = cmd.wz; estop = cmd.estop;
            last = std::chrono::steady_clock::now();
        }
        double age = std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count();
        bool safe = estop || age > 0.5;
        float cx = safe ? 0.f : std::clamp(vx, -1.0f, 1.0f);
        float cy = safe ? 0.f : std::clamp(vy, -0.5f, 0.5f);
        float cw = safe ? 0.f : std::clamp(wz, -1.0f, 1.0f);
        unitree_api::msg::dds_::Request_ req;
        req.header().identity().id(++seq);
        req.header().identity().api_id(1008);
        req.header().policy().priority(0);
        req.header().policy().noreply(false);
        req.header().lease().id(0);
        char param[96];
        snprintf(param, sizeof(param), R"({"x":%.3f,"y":%.3f,"z":%.3f})", cx, cy, cw);
        req.parameter(param);
        pub.Write(req);
        if (++tick % 20 == 0)
            std::cout << "Move(" << cx << "," << cy << "," << cw << ")"
                      << (safe ? " safe" : "") << " ok=" << g_ok.load() << " err=" << g_err.load() << std::endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (int i = 0; i < 5; ++i) {
        unitree_api::msg::dds_::Request_ req;
        req.header().identity().id(++seq);
        req.header().identity().api_id(1008);
        req.header().policy().noreply(true);
        req.header().lease().id(0);
        req.parameter(R"({"x":0.0,"y":0.0,"z":0.0})");
        pub.Write(req);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    close(fd);
    std::cout << "stopped" << std::endl;
    return 0;
}
