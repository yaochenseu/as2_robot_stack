// 单次发送 sport API 请求并打印返回码
// 用法: ./sport_req <api_id> [参数JSON]
//   1001 Damp, 1002 BalanceStand, 1003 StopMove, 1004 StandUp,
//   1005 StandDown, 1006 RecoveryStand, 1008 Move
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/internal/internal_idl_decl/Request_.hpp>
#include <unitree/robot/internal/internal_idl_decl/Response_.hpp>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
using namespace unitree::robot;

static std::atomic<int> g_last{-999};
static void onResp(const void* data) {
    auto* r = static_cast<const unitree_api::msg::dds_::Response_*>(data);
    int code = r->header().status().code();
    if (r->header().identity().api_id() != 0) {
        g_last = code;
        printf("response api_id=%ld code=%d\n", (long)r->header().identity().api_id(), code);
        fflush(stdout);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s <api_id> [parameter]\n", argv[0]); return 1; }
    int api_id = atoi(argv[1]);
    const char* param = (argc > 2) ? argv[2] : "";
    ChannelFactory::Instance()->Init(0, "eth10");
    ChannelPublisher<unitree_api::msg::dds_::Request_> pub("rt/api/sport/request");
    pub.InitChannel();
    ChannelSubscriber<unitree_api::msg::dds_::Response_> sub("rt/api/sport/response", onResp, 10);
    sub.InitChannel();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    unitree_api::msg::dds_::Request_ req;
    req.header().identity().id(1);
    req.header().identity().api_id(api_id);
    req.header().policy().priority(0);
    req.header().policy().noreply(false);
    req.header().lease().id(0);
    req.parameter(param);
    printf("send api_id=%d param='%s'\n", api_id, param);
    fflush(stdout);
    pub.Write(req);
    for (int i = 0; i < 40 && g_last == -999; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (g_last == -999) printf("no response (timeout)\n");
    return (g_last == 0) ? 0 : 2;
}
