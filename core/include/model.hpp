#pragma once
#include "arena.hpp"
#include "tensor.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace khoai {

// Con trỏ view tới trọng số của 1 tầng Transformer trong StaticArena
struct LayerWeights {
    const float* attn_norm = nullptr;
    const float* ffn_norm  = nullptr;
    Q4Matrix wq;
    Q4Matrix wk;
    Q4Matrix wv;
    Q4Matrix wo;
    Q4Matrix w_gate;
    Q4Matrix w_up;
    Q4Matrix w_down;
};

// Bộ đệm trạng thái suy luận (KV Cache + Activations) cấp phát tĩnh 100%
struct RunState {
    float* x      = nullptr; // [d_model]
    float* xb     = nullptr; // [d_model]
    float* xb2    = nullptr; // [d_model]
    float* hb     = nullptr; // [d_ff]
    float* hb2    = nullptr; // [d_ff]
    float* q      = nullptr; // [d_model]
    float* k      = nullptr; // [kv_dim]
    float* v      = nullptr; // [kv_dim]
    float* att    = nullptr; // [n_heads * max_seq_len]
    float* logits = nullptr; // [vocab_size]

    // KV Cache cho toàn bộ các tầng: [n_layers, max_seq_len, kv_dim]
    float* key_cache   = nullptr;
    float* value_cache = nullptr;
};

class KhoaiTransformer {
public:
    explicit KhoaiTransformer(StaticArena& arena);

    // Nạp trọng số từ data/model/khoai_*.bin vào StaticArena
    bool load_weights(const std::string& bin_path);

    // Chạy Forward Pass cho 1 token tại vị trí pos, trả về con trỏ mảng logits[vocab_size]
    const float* forward(uint32_t token_id, std::size_t pos);
    void reset_kv_cache() noexcept;
    void keep_prefix_kv_cache(std::size_t prefix_tokens);
    std::size_t cached_tokens() const noexcept { return cached_tokens_; }

    const ModelHeader& config() const noexcept { return header_; }

private:
    Q4Matrix read_q4_matrix(std::FILE* f, std::size_t rows, std::size_t cols);
    float* read_f32_vector(std::FILE* f, std::size_t len);

    StaticArena& arena_;
    ModelHeader header_{};

    const float* final_norm_ = nullptr;
    Q4Matrix tok_embeddings_{};
    std::vector<LayerWeights> layers_;
    RunState state_{};
    std::size_t cached_tokens_ = 0;
};

} // namespace khoai
