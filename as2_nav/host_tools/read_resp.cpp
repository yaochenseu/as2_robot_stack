#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/internal/internal_idl_decl/Response_.hpp>
#include <chrono>
#include <thread>
#include <cstdio>
using namespace unitree::robot;
int main() {
    ChannelFactory::Instance()->Init(0, "eth10");
    ChannelSubscriber<unitree_api::msg::dds_::Response_> sub("rt/api/sport/response");
    sub.InitChannel([](const void* d){
        auto* r = static_cast<const unitree_api::msg::dds_::Response_*>(d);
        printf("resp api_id=%ld code=%d\n", (long)r->header().identity().api_id(), r->header().status().code());
        fflush(stdout);
    }, 20);
    std::this_thread::sleep_for(std::chrono::seconds(4));
    return 0;
}
