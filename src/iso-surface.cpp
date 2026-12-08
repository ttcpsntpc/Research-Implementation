#include "iso-surface.h"
#include <ctime>
#include <cmath> 
#include <chrono>
using namespace chrono;

vector<Vertex_c> MarchingCubeMethod(VolumeData &df_data, float isoValue, glm::vec3 color) {
    auto start = steady_clock::now();
    
    vector<Vertex_c> vertices;

    size_t start_time, end_time;
    start_time = clock();
    
    int width = df_data.resolution[0];
    int height = df_data.resolution[1];
    int depth = df_data.resolution[2];

    glm::vec3 vertice_offset[8] = {
        {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}
    };
    int edge_vertices[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0}, 
        {4, 5}, {5, 6}, {6, 7}, {7, 4},
        {4, 0}, {5, 1}, {6, 2}, {7, 3}
    };

    int edgeTable_value;
    for (int k = 0; k < depth - 1; k++) {
        for (int j = 0; j < height - 1; j++) {
            for (int i = 0; i < width - 1; i++) {
                glm::vec3 vertices_pos[8];
                float vertices_value[8];
                glm::vec3 inter_pos[12];
                for(int p = 0; p < 8; p++) 
                    vertices_pos[p] = glm::vec3(i, j, k) + vertice_offset[p];

                // 存八個點的值並算index
                int index = 0, op = 1;
                for(int p = 0; p < 8; p++) {
                    vertices_value[p] = abs(df_data((int)vertices_pos[p].x, (int)vertices_pos[p].y, (int)vertices_pos[p].z));
                    
                    if(vertices_value[p] >= isoValue)
                        index += op;
                    op *= 2;
                }

                if (index == 0 || index == 255) continue;
                
                // 查表看和哪條邊有交點並內插出位置 
                edgeTable_value = cell::edgeTable[index];

                for(int e = 0; e < 12; e++) {
                    if(edgeTable_value % 2 == 1) {
                        glm::vec3 v0 = vertices_pos[edge_vertices[e][0]];
                        glm::vec3 v1 = vertices_pos[edge_vertices[e][1]];
                        float i0 = vertices_value[edge_vertices[e][0]];
                        float i1 = vertices_value[edge_vertices[e][1]];
                        if(fabs(i1 - i0) < 0.1) { 
                            inter_pos[e] = (v0 + v1) / 2.0f;
                        } else {
                            inter_pos[e] = v0 + (isoValue - i0) / (i1 - i0) * (v1 - v0);
                        }
                    }
                    edgeTable_value /= 2;
                    if(edgeTable_value == 0) break;
                }

                // 查表依序算出三角形的頂點和法向量後存起來
                int *triangle_vertices_list = cell::triangleTable[index]; 
                glm::vec3 p[3];
                int p_index = 0;
                glm::vec3 gradient(0.0f);

                for(int t = 0; t < 16; t++) {
                    if(triangle_vertices_list[t] == -1) break;
                    
                    // 計算三角片三個點形成的 gradient (前微法)
                    glm::vec3 v0 = vertices_pos[edge_vertices[triangle_vertices_list[t]][0]];
                    glm::vec3 v1 = vertices_pos[edge_vertices[triangle_vertices_list[t]][1]];
                    glm::vec3 d = v1 - v0; // 連成邊的兩個點一定只在某一維index差一
                    float diff = vertices_value[edge_vertices[triangle_vertices_list[t]][1]] - vertices_value[edge_vertices[triangle_vertices_list[t]][0]];
                    if(d.x != 0) 
                        gradient.x = diff / d.x;
                    else if(d.y != 0) 
                        gradient.y = diff / d.y;
                    else if(d.z != 0) 
                        gradient.z = diff / d.z;

                    p[p_index++] = inter_pos[triangle_vertices_list[t]];
                    
                    if(p_index == 3) {
                        glm::vec3 v1 = p[1] - p[0]; // 向量 V1 = p1 - p0
                        glm::vec3 v2 = p[2] - p[0]; // 向量 V2 = p2 - p0
                        
                        // corss product (V1 x V2)
                        glm::vec3 n = glm::cross(v1, v2);
                        // float nx = v1[1]*v2[2] - v1[2]*v2[1];
                        // float ny = v1[2]*v2[0] - v1[0]*v2[2];
                        // float nz = v1[0]*v2[1] - v1[1]*v2[0];
                        
                        // normalize
                        float length = glm::length(n);
                        if (length > 0.00001f && length != 1.0f) {
                            n /= length;
                        }
                        
                        // 讓normal永遠朝外面 (梯度大的方向)
                        if(glm::dot(n, gradient) < 0)
                            n = -n;

                        vertices.push_back(Vertex_c{{p[0][0], p[0][1], p[0][2]}, {color.r, color.g, color.b}, {}, {n.x, n.y, n.z}});
                        vertices.push_back(Vertex_c{{p[1][0], p[1][1], p[1][2]}, {color.r, color.g, color.b}, {}, {n.x, n.y, n.z}});
                        vertices.push_back(Vertex_c{{p[2][0], p[2][1], p[2][2]}, {color.r, color.g, color.b}, {}, {n.x, n.y, n.z}});
                        
                        p_index = 0;
                        gradient = glm::vec3(0.0f);
                    }
                }


            }
        }
    }

    auto end = steady_clock::now();
    auto diff = duration<double>(end - start);
    cout<<"Marching cube time: "<<diff.count()<<" s\n"<<endl;

    return vertices;
}