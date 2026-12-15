#pragma once
#include "tensor.hpp"
#include <cstddef>

namespace khoai {

// Chuyển đổi IEEE 754 float16 (uint16_t) sang float32 chuẩn xác
float fp16_to_fp32(uint16_t h) noexcept;

// RMSNorm: out[i] = (x[i] / rms(x)) * weight[i]
void rmsnorm(float* out, const float* x, const float* weight, std::size_t size, float eps) noexcept;

// Nhân ma trận Q4_0 với vector float32: out[rows] = W[rows, cols] * x[cols]
void matmul_q4_0(float* out, const Q4Matrix& w, const float* x) noexcept;

// Giải nén 1 hàng của ma trận Q4_0 ra vector float32 (dùng cho Token Embedding lookup)
void dequantize_row_q4_0(float* out, const Q4Matrix& w, std::size_t row_idx) noexcept;

// Softmax tại chỗ cho mảng logits
void softmax(float* x, std::size_t size) noexcept;

} // namespace khoai