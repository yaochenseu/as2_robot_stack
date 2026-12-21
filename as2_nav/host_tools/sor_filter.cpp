// SOR 离群点滤波：可选先体素降采样，再做 StatisticalOutlierRemoval
// 用法: ./sor_filter in.pcd out.pcd [voxel=0.05] [meanK=20] [std=1.0]
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/voxel_grid.h>
#include <iostream>
#include <cmath>

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: " << argv[0] << " in.pcd out.pcd [voxel] [meanK] [std]\n"; return 1; }
    float voxel = (argc > 3) ? atof(argv[3]) : 0.05f;
    int meanK   = (argc > 4) ? atoi(argv[4]) : 20;
    float stdv  = (argc > 5) ? atof(argv[5]) : 1.0f;

    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
    if (pcl::io::loadPCDFile(argv[1], *cloud) < 0) { std::cerr << "load failed\n"; return 2; }
    std::cout << "input: " << cloud->size() << " points\n";

    pcl::PointCloud<pcl::PointXYZI>::Ptr work(new pcl::PointCloud<pcl::PointXYZI>);
    if (voxel > 0) {
        pcl::VoxelGrid<pcl::PointXYZI> vg;
        vg.setInputCloud(cloud);
        vg.setLeafSize(voxel, voxel, voxel);
        vg.filter(*work);
        std::cout << "after voxel " << voxel << "m: " << work->size() << " points\n";
    } else { *work = *cloud; }

    pcl::PointCloud<pcl::PointXYZI>::Ptr out(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::StatisticalOutlierRemoval<pcl::PointXYZI> sor;
    sor.setInputCloud(work);
    sor.setMeanK(meanK);
    sor.setStddevMulThresh(stdv);
    sor.filter(*out);
    std::cout << "after SOR(k=" << meanK << ", std=" << stdv << "): " << out->size() << " points\n";

    // 统计包围盒和远处点数
    auto stats = [](const pcl::PointCloud<pcl::PointXYZI>::Ptr& c, const char* tag) {
        if (c->empty()) return;
        float x0=1e9,x1=-1e9,y0=1e9,y1=-1e9,z0=1e9,z1=-1e9; long far=0;
        for (auto& p : c->points) {
            x0=std::min(x0,p.x); x1=std::max(x1,p.x);
            y0=std::min(y0,p.y); y1=std::max(y1,p.y);
            z0=std::min(z0,p.z); z1=std::max(z1,p.z);
            if (p.x*p.x+p.y*p.y > 400.f) far++;
        }
        std::cout << tag << " bbox x[" << x0 << "," << x1 << "] y[" << y0 << "," << y1 << "] z[" << z0 << "," << z1 << "] r>20m:" << far << "\n";
    };
    stats(cloud, "before"); stats(out, "after");

    if (pcl::io::savePCDFileBinary(argv[2], *out) < 0) { std::cerr << "save failed\n"; return 3; }
    std::cout << "saved " << argv[2] << "\n";
    return 0;
}
