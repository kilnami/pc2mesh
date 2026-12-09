// PCL Supervoxel + LCCP adapter. Input contains XYZ, normals and RGB only.
#include <pcl/pcl_config.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/supervoxel_clustering.h>
#include <pcl/segmentation/lccp_segmentation.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc != 9) throw std::runtime_error("usage: lccp input.bin output.bin voxel seed concavity smoothness color_weight min_merge_supervoxels");
    const float voxel = std::stof(argv[3]), seed = std::stof(argv[4]);
    const float concavity = std::stof(argv[5]), smoothness = std::stof(argv[6]), color = std::stof(argv[7]);
    const int min_merge = std::stoi(argv[8]);
    if (!(voxel > 0 && seed >= 2*voxel && concavity >= 0 && concavity <= 180 && smoothness >= 0 && color >= 0 && min_merge >= 0))
      throw std::runtime_error("invalid segmentation parameters");
    std::ifstream input(argv[1], std::ios::binary);
    std::uint64_t count = 0;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!input || count == 0 || count > 20000000) throw std::runtime_error("invalid point count");
    using Point = pcl::PointXYZRGBA;
    auto cloud = pcl::make_shared<pcl::PointCloud<Point>>();
    auto normals = pcl::make_shared<pcl::PointCloud<pcl::Normal>>();
    cloud->resize(count); normals->resize(count);
    for (std::size_t i = 0; i < count; ++i) {
      float row[9]; input.read(reinterpret_cast<char*>(row), sizeof(row));
      if (!input) throw std::runtime_error("truncated point input");
      for (float x : row) if (!std::isfinite(x)) throw std::runtime_error("nonfinite input");
      const float norm = std::sqrt(row[3]*row[3]+row[4]*row[4]+row[5]*row[5]);
      if (norm < 1e-6) throw std::runtime_error("zero normal");
      auto& p = (*cloud)[i]; p.x=row[0]; p.y=row[1]; p.z=row[2];
      p.r=std::uint8_t(std::round(std::max(0.f,std::min(1.f,row[6]))*255));
      p.g=std::uint8_t(std::round(std::max(0.f,std::min(1.f,row[7]))*255));
      p.b=std::uint8_t(std::round(std::max(0.f,std::min(1.f,row[8]))*255)); p.a=255;
      auto& n = (*normals)[i]; n.normal_x=row[3]/norm; n.normal_y=row[4]/norm; n.normal_z=row[5]/norm; n.curvature=0;
    }
    if (input.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error("extra input bytes");
    auto start = std::chrono::steady_clock::now();
    pcl::SupervoxelClustering<Point> super(voxel, seed);
    super.setUseSingleCameraTransform(false); // metric, multi-view indoor cloud
    super.setInputCloud(cloud); super.setNormalCloud(normals);
    super.setColorImportance(color); super.setSpatialImportance(0.4f); super.setNormalImportance(1.f);
    std::map<std::uint32_t, pcl::Supervoxel<Point>::Ptr> patches;
    super.extract(patches);
    if (patches.empty()) throw std::runtime_error("no supervoxels; use a smaller seed resolution");
    std::multimap<std::uint32_t,std::uint32_t> adjacency;
    super.getSupervoxelAdjacency(adjacency);
    auto sv = super.getLabeledCloud();
    auto segments = *sv;
    pcl::LCCPSegmentation<Point> lccp;
    lccp.setConcavityToleranceThreshold(concavity);
    lccp.setSmoothnessCheck(true, voxel, seed, smoothness);
    lccp.setSanityCheck(true); lccp.setKFactor(0); lccp.setMinSegmentSize(min_merge);
    lccp.setInputSupervoxels(patches, adjacency); lccp.segment(); lccp.relabelCloud(segments);
    if (sv->size()!=count || segments.size()!=count) throw std::runtime_error("point count changed");
    std::vector<std::uint32_t> labels(count), superlabels(count);
    std::set<std::uint32_t> ids;
    std::size_t unassigned=0;
    for (std::size_t i=0; i<count; ++i) {
      if ((*sv)[i].x!=(*cloud)[i].x || (*sv)[i].y!=(*cloud)[i].y || (*sv)[i].z!=(*cloud)[i].z)
        throw std::runtime_error("point order changed");
      superlabels[i]=(*sv)[i].label;
      labels[i]=superlabels[i]==0 ? 0 : segments[i].label;
      if (labels[i]) ids.insert(labels[i]); else ++unassigned;
    }
    std::ofstream output(argv[2],std::ios::binary);
    output.write(reinterpret_cast<char*>(&count),sizeof(count));
    output.write(reinterpret_cast<char*>(superlabels.data()),count*sizeof(std::uint32_t));
    output.write(reinterpret_cast<char*>(labels.data()),count*sizeof(std::uint32_t));
    if (!output) throw std::runtime_error("cannot write labels");
    auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout << "{\"pcl_version\":\"" << PCL_VERSION_PRETTY << "\",\"input_points\":" << count
              << ",\"supervoxels\":" << patches.size() << ",\"segments\":" << ids.size()
              << ",\"unassigned\":" << unassigned << ",\"elapsed_seconds\":" << elapsed << "}\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
