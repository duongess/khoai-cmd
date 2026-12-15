#include "simd_kernels.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace khoai {

float fp16_to_fp32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f_bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112) << 23) | (mant << 13);
    }

    float res = 0.0f;
    std::memcpy(&res, &f_bits, sizeof(float));
    return res;
}

void rmsnorm(float* out, const float* x, const float* weight, std::size_t size, float eps) noexcept {
    if (!out || !x || !weight || size == 0) return;

    float ss = 0.0f;
    std::size_t i = 0;

#if defined(__AVX2__)
    __m256 sum_vec = _mm256_setzero_ps();
    for (; i + 8 <= size; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        sum_vec = _mm256_fmadd_ps(vx, vx, sum_vec);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, sum_vec);
    for (int k = 0; k < 8; ++k) ss += tmp[k];
#elif defined(__ARM_NEON)
    float32x4_t sum_vec = vdupq_n_f32(0.0f);
    for (; i + 4 <= size; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        sum_vec = vfmaq_f32(sum_vec, vx, vx);
    }
    ss += vaddvq_f32(sum_vec);
#endif

    for (; i < size; ++i) {
        ss += x[i] * x[i];
    }

    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(size) + eps);

    i = 0;
#if defined(__AVX2__)
    __m256 v_inv = _mm256_set1_ps(inv_rms);
    for (; i + 8 <= size; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(weight + i);
        __m256 vout = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw);
        _mm256_storeu_ps(out + i, vout);
    }
#elif defined(__ARM_NEON)
    float32x4_t v_inv = vdupq_n_f32(inv_rms);
    for (; i + 4 <= size; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(weight + i);
        float32x4_t vout = vmulq_f32(vmulq_f32(vx, v_inv), vw);
        vst1q_f32(out + i, vout);
    }
#endif

    for (; i < size; ++i) {
        out[i] = (x[i] * inv_rms) * weight[i];
    }
}

void dequantize_row_q4_0(float* out, const Q4Matrix& w, std::size_t row_idx) noexcept {
    if (!out || !w.blocks || row_idx >= w.rows) return;

    const std::size_t blocks_per_row = w.cols / Q4_BLOCK_SIZE;
    const BlockQ4_0* row_blocks = w.blocks + row_idx * blocks_per_row;

    for (std::size_t b = 0; b < blocks_per_row; ++b) {
        const float scale = fp16_to_fp32(row_blocks[b].scale_fp16);
        const uint8_t* qs = row_blocks[b].qs;
        float* dst = out + b * Q4_BLOCK_SIZE;

        for (std::size_t j = 0; j < 16; ++j) {
            const int q0 = static_cast<int>(qs[j] & 0x0F) - 8;
            const int q1 = static_cast<int>((qs[j] >> 4) & 0x0F) - 8;
            dst[j * 2]     = static_cast<float>(q0) * scale;
            dst[j * 2 + 1] = static_cast<float>(q1) * scale;
        }
    }
}

void matmul_q4_0(float* out, const Q4Matrix& w, const float* x) noexcept {
    if (!out || !w.blocks || !x) return;

    const std::size_t blocks_per_row = w.cols / Q4_BLOCK_SIZE;

    #pragma omp parallel for schedule(static) if(w.rows >= 64) num_threads(4)
    for (std::size_t r = 0; r < w.rows; ++r) {
        const BlockQ4_0* row_blocks = w.blocks + r * blocks_per_row;
        float row_sum = 0.0f;

#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        const __m256i offset_8 = _mm256_set1_epi8(8);

        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const float scale = fp16_to_fp32(row_blocks[b].scale_fp16);
            const __m256 v_scale = _mm256_set1_ps(scale);
            const float* xb = x + b * Q4_BLOCK_SIZE;

            // Tải 16 bytes (32 nibbles) vào thanh ghi 128-bit
            __m128i raw_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_blocks[b].qs));

            // Tách nibble thấp (phần tử chẵn) và nibble cao (phần tử lẻ)
            __m128i low_nibbles  = _mm_and_si128(raw_bytes, _mm_set1_epi8(0x0F));
            __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(raw_bytes, 4), _mm_set1_epi8(0x0F));

            // Đan xen lại đúng thứ tự 0, 1, 2, ..., 31 trong thanh ghi 256-bit
            __m128i inter_lo = _mm_unpacklo_epi8(low_nibbles, high_nibbles);
            __m128i inter_hi = _mm_unpackhi_epi8(low_nibbles, high_nibbles);
            __m256i q_u8 = _mm256_set_m128i(inter_hi, inter_lo);
            __m256i q_i8 = _mm256_sub_epi8(q_u8, offset_8);

            // Chuyển 32 số int8 -> 4 nhóm 8 số float32 và nhân tích lũy FMA với x
            __m128i lo_16 = _mm256_castsi256_si128(q_i8);
            __m128i hi_16 = _mm256_extracti128_si256(q_i8, 1);

            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_16));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_16, 8)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_16));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_16, 8)));

            __m256 block_dot = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
            block_dot = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), block_dot);
            block_dot = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), block_dot);
            block_dot = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), block_dot);

            acc = _mm256_fmadd_ps(block_dot, v_scale, acc);
        }

        alignas(32) float sum_arr[8];
        _mm256_store_ps(sum_arr, acc);
        for (int k = 0; k < 8; ++k) row_sum += sum_arr[k];

#elif defined(__ARM_NEON)
        float32x4_t acc = vdupq_n_f32(0.0f);
        const uint8x16_t mask_low = vdupq_n_u8(0x0F);
        const int8x16_t offset_8  = vdupq_n_s8(8);

        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const float scale = fp16_to_fp32(row_blocks[b].scale_fp16);
            const float32x4_t v_scale = vdupq_n_f32(scale);
            const float* xb = x + b * Q4_BLOCK_SIZE;

            uint8x16_t raw = vld1q_u8(row_blocks[b].qs);
            int8x16_t q_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_low)), offset_8);
            int8x16_t q_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), offset_8);

            // Đan xen các phần tử chẵn/lẻ đúng thứ tự
            int8x16x2_t zipped = vzipq_s8(q_lo, q_hi);

            int16x8_t s16_0 = vmovl_s8(vget_low_s8(zipped.val[0]));
            int16x8_t s16_1 = vmovl_s8(vget_high_s8(zipped.val[0]));
            int16x8_t s16_2 = vmovl_s8(vget_low_s8(zipped.val[1]));
            int16x8_t s16_3 = vmovl_s8(vget_high_s8(zipped.val[1]));

            float32x4_t b_dot = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_0))), vld1q_f32(xb));
            b_dot = vfmaq_f32(b_dot, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_0))), vld1q_f32(xb + 4));
            b_dot = vfmaq_f32(b_dot, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_1))), vld1q_f32(xb + 8));
            b_dot = vfmaq_f32(b_dot, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_1))), vld1q_f32(xb + 12));
            b_dot = vfmaq_f32(b_dot, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_2))), vld1q_f32(xb + 16));
            b_dot = vfmaq_f32(b_dot, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_2))), vld1q_f32(xb + 20));
            b_dot = vfmaq_f32(b_dot, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_3))), vld1q_f32(xb + 24));
            b_dot = vfmaq_f32(b_dot, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_3))), vld1q_f32(xb + 28));

            acc = vfmaq_f32(acc, b_dot, v_scale);
        }
        row_sum = vaddvq_f32(acc);

#else
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const float scale = fp16_to_fp32(row_blocks[b].scale_fp16);
            const uint8_t* qs = row_blocks[b].qs;
            const float* xb = x + b * Q4_BLOCK_SIZE;

            float block_dot = 0.0f;
            for (std::size_t j = 0; j < 16; ++j) {
                const float q0 = static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8);
                const float q1 = static_cast<float>(static_cast<int>((qs[j] >> 4) & 0x0F) - 8);
                block_dot += q0 * xb[j * 2] + q1 * xb[j * 2 + 1];
            }
            row_sum += block_dot * scale;
        }
#endif
        out[r] = row_sum;
    }
}

void softmax(float* x, std::size_t size) noexcept {
    if (!x || size == 0) return;

    float max_val = x[0];
    for (std::size_t i = 1; i < size; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    for (std::size_t i = 0; i < size; ++i) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }

    const float inv_sum = 1.0f / sum;
    for (std::size_t i = 0; i < size; ++i) {
        x[i] *= inv_sum;
    }
}

} // namespace khoai
