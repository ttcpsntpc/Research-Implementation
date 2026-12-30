#ifndef READ_FILE_H
#define READ_FILE_H

#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include "vertex.h"
using namespace std;

#define RESOLUTION 64 // 預設regular grid大小

enum SampleType
{
    INT, UNSIGNED_INT, CHAR, UNSIGNED_CHAR, FLOAT, UNSIGNED_SHORT, SHORT, DOUBLE
};
enum EndianType
{
    LITTLE, BIG
};

///// 各種資料格式 /////
struct VecData {
    int resolution[2] = {0, 0};
    vector<glm::vec2> data;
    float max_speed = 0.0f;
    
    int idx(int i, int j) const { 
        return j * resolution[0] + i; 
    }

    inline glm::vec2& operator()(int i, int j) {
        return data[idx(i, j)];
    }
};
struct VolumeVec3Data {
    glm::ivec3 resolution; // [width, height, depth]

    vector<glm::vec3> voxel_data; // 真正存放體素資料

    int idx(int i, int j, int k) const {
        return k * resolution[0] * resolution[1] + j * resolution[0] + i;
    }
    
    inline glm::vec3& operator()(int i, int j, int k) {
        return voxel_data[idx(i, j, k)];
    }
};

// 用regular grid存放scalar (intensity) 的voxel
struct VolumeData { 
    // 一個VolumeData也只有一組infdata跟rawdata 乾脆合併
    string file_name; // 檔名 
    
    // struct InfData {} inf_data;
    glm::ivec3 resolution; // [width, height, depth]
    SampleType sample_type;
    glm::vec3 voxel_size;
    EndianType endian = LITTLE;
    glm::vec3 max, min; // 實際位置最大值
    double maximum, minimum; // 最大值

    // struct RawData {} volume_data;
    int size; // 幾個voxels
    int intensity_counts[256] = {0};
    vector<double> voxel_data; // 真正存放體素資料

    int idx(int i, int j, int k) const {
        return k * resolution[0] * resolution[1] + j * resolution[0] + i;
    }
    
    inline double& operator()(int i, int j, int k) {
        return voxel_data[idx(i, j, k)];
    }
};

struct TxtData {
    int resolution;
    int dimension;
    vector<glm::vec3> weight;
    glm::vec3 max, min;
};


///// 讀各種檔案 /////
VolumeData ReadVolumeFile(const char *inf_filename, const char *raw_filename, bool isNormalized); // 讀一般unsigned char的體素資料
bool ReadInfFile(const char *inf_filename, VolumeData &volume_data);
bool ReadRawFile(const char *raw_filename, VolumeData &volume_data, bool isNormalized);

VecData ReadVecFile(const char *vec_filename);
TxtData ReadTxtFile(const char *txt_filename);
VolumeData ReadStlFile(const char *stl_filename, vector<Vertex_c> *vertices_tri);
VolumeData ReadObjFile(const char *stl_filename, vector<Vertex_c> *vertices_tri);

///// 一些中間函式 /////
void triangle2voxel(VolumeData &volume_data, glm::vec3 triangle_vertex[3]); // voxelization
template <typename T>
T ReadAndConvert(EndianType endian, std::ifstream& ifs);

///// 做資料後處裡 /////
vector<unsigned char> cumulativeDistributionEqualization(VolumeData &volume_data);
vector<unsigned char> adaptiveHistogramEqualization(VolumeData &volume_data, int side);
vector<unsigned char> CLAHE(VolumeData &volume_data, int block_edge, float threshold);

///// 寫各種檔案 /////
void WriteVolumeFile(VolumeData &volume_data, string file_name); 
bool WriteInfFile(VolumeData &volume_data, string file_name);
bool WriteRawFile(VolumeData &volume_data, string file_name);

///// 其他 /////
void showVolumeFileInfo(VolumeData &volume_data);

#endif