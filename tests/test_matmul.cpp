#include "simd_kernels.hpp"
#include <array>
#include <cmath>

int main() {
    std::array<khoai::BlockQ4_0, 2> blocks{};
    blocks[0].scale_fp16 = 0x3c00; // 1.0
    blocks[1].scale_fp16 = 0x3800; // 0.5
    blocks[0].qs[0] = 0x79; // +1, -1
    blocks[1].qs[0] = 0x8a; // +2, 0
    for (int i = 1; i < 16; ++i) {
        blocks[0].qs[i] = 0x88;
        blocks[1].qs[i] = 0x88;
    }
    const khoai::Q4Matrix matrix{blocks.data(), 2, 32};
    std::array<float, 32> input{};
    input.fill(1.0f);
    float output[2]{};
    khoai::matmul_q4_0(output, matrix, input.data());
    if (std::fabs(output[0]) > 1e-6f || std::fabs(output[1] - 1.0f) > 1e-6f) return 1;
    std::array<float, 32> row{};
    khoai::dequantize_row_q4_0(row.data(), matrix, 1);
    if (row[0] != 1.0f || row[1] != 0.0f || row[2] != 0.0f) return 1;
    return 0;
}
