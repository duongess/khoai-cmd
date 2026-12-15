#pragma once
#include <cstdint>
#include <cstddef>

namespace khoai {

constexpr uint32_t KHOAI_MAGIC = 0x4B484F41; // "KHOA"
constexpr uint32_t KHOAI_VERSION = 1;
constexpr uint32_t KHOAI_QUANT_Q4_0 = 1;
constexpr std::size_t Q4_BLOCK_SIZE = 32;

// Khớp chính xác 64 bytes Header xuất từ Python config.py
#pragma pack(push, 1)
struct ModelHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t d_ff;
    uint32_t max_seq_len;
    uint32_t quant_type;
    uint8_t  reserved[24];
};
#pragma pack(pop)
static_assert(sizeof(ModelHeader) == 64, "ModelHeader bat buoc phai dung 64 bytes");

// Khớp chính xác 18 bytes mỗi block Q4_0: 2 bytes fp16 scale + 16 bytes (32 nibbles)
#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t scale_fp16;
    uint8_t  qs[16];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 bat buoc phai dung 18 bytes");

// Con trỏ view tới ma trận đã lượng tử hóa Q4_0 trong Arena
struct Q4Matrix {
    const BlockQ4_0* blocks = nullptr;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

} // namespace khoai