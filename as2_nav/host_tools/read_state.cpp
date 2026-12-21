#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <chrono>
#include <thread>
#include <cstdio>
using namespace unitree::robot;
using unitree_go::msg::dds_::SportModeState_;
int main(int argc, char** argv) {
    ChannelFactory::Instance()->Init(0, "eth10");
    ChannelSubscriber<SportModeState_> sub("rt/sportmodestate");
    sub.InitChannel([](const void* d){
        auto* s = static_cast<const SportModeState_*>(d);
        printf("mode=%u gait=%u pos=(%.2f,%.2f,%.2f) err=%u\n",
               s->mode(), s->gait_type(), s->position()[0], s->position()[1], s->position()[2], s->error_code());
        fflush(stdout);
    }, 10);
    std::this_thread::sleep_for(std::chrono::seconds(4));
    return 0;
}
