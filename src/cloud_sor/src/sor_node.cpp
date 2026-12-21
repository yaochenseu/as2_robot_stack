#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/PointIndices.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <cstring>
#include <vector>

using sensor_msgs::msg::PointCloud2;

class SorNode : public rclcpp::Node {
public:
  SorNode() : Node("cloud_sor") {
    mean_k_ = declare_parameter<int>("mean_k", 20);
    std_mul_ = declare_parameter<double>("std_mul", 1.0);
    in_topic_ = declare_parameter<std::string>("in_topic", "/utlidar/cloud_livox_mid360");
    out_topic_ = declare_parameter<std::string>("out_topic", "/sor/cloud");
    auto qos = rclcpp::QoS(5).reliability(rclcpp::ReliabilityPolicy::Reliable);
    sub_ = create_subscription<PointCloud2>(in_topic_, qos,
      std::bind(&SorNode::cb, this, std::placeholders::_1));
    pub_ = create_publisher<PointCloud2>(out_topic_, 10);
    RCLCPP_INFO(get_logger(), "SOR(index-based): in=%s out=%s k=%d std=%.2f",
                in_topic_.c_str(), out_topic_.c_str(), mean_k_, std_mul_);
  }
private:
  void cb(const PointCloud2::SharedPtr msg) {
    if (msg->width * msg->height == 0) return;
    pcl::PointCloud<pcl::PointXYZI>::Ptr in(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*msg, *in);

    pcl::StatisticalOutlierRemoval<pcl::PointXYZI> sor;
    sor.setInputCloud(in);
    sor.setMeanK(mean_k_);
    sor.setStddevMulThresh(std_mul_);
    std::vector<int> keep;
    sor.filter(keep);   // 保留点的索引（inliers）

    PointCloud2 out;
    out.header = msg->header;
    out.fields = msg->fields;          // 字段定义原样保留
    out.is_bigendian = msg->is_bigendian;
    out.point_step = msg->point_step;
    out.height = 1;
    out.width = keep.size();
    out.row_step = out.point_step * out.width;
    out.is_dense = msg->is_dense;
    out.data.resize(out.row_step);
    const uint8_t* src = msg->data.data();
    uint8_t* dst = out.data.data();
    for (size_t i = 0; i < keep.size(); ++i) {
      std::memcpy(dst + i * out.point_step,
                  src + (size_t)keep[i] * msg->point_step,
                  out.point_step);
    }
    if (pub_->get_subscription_count() == 0) return;
    pub_->publish(out);
    static int n = 0;
    if (++n % 20 == 0)
      RCLCPP_INFO(get_logger(), "in=%zu keep=%zu (removed %zu)",
                  in->size(), keep.size(), in->size() - keep.size());
  }
  int mean_k_; double std_mul_; std::string in_topic_, out_topic_;
  rclcpp::Subscription<PointCloud2>::SharedPtr sub_;
  rclcpp::Publisher<PointCloud2>::SharedPtr pub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SorNode>());
  rclcpp::shutdown();
  return 0;
}
