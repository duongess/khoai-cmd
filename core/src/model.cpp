#include "model.hpp"
#include "simd_kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace khoai {

KhoaiTransformer::KhoaiTransformer(StaticArena& arena) : arena_(arena) {}

float* KhoaiTransformer::read_f32_vector(std::FILE* f, std::size_t len) {
    float* ptr = arena_.alloc<float>(len);
    if (std::fread(ptr, sizeof(float), len, f) != len) {
        throw std::runtime_error("Loi doc vector float32 tu file trong so.");
    }
    return ptr;
}

Q4Matrix KhoaiTransformer::read_q4_matrix(std::FILE* f, std::size_t rows, std::size_t cols) {
    if (cols % Q4_BLOCK_SIZE != 0) {
        throw std::runtime_error("So cot ma tran Q4_0 khong chia het cho 32.");
    }
    const std::size_t num_blocks = (rows * cols) / Q4_BLOCK_SIZE;
    BlockQ4_0* ptr = arena_.alloc<BlockQ4_0>(num_blocks);

    if (std::fread(ptr, sizeof(BlockQ4_0), num_blocks, f) != num_blocks) {
        throw std::runtime_error("Loi doc ma tran Q4_0 tu file trong so.");
    }
    return Q4Matrix{ptr, rows, cols};
}

bool KhoaiTransformer::load_weights(const std::string& bin_path) {
    std::FILE* f = std::fopen(bin_path.c_str(), "rb");
    if (!f) return false;

    if (std::fread(&header_, sizeof(ModelHeader), 1, f) != 1) {
        std::fclose(f);
        return false;
    }

    if (header_.magic != KHOAI_MAGIC || header_.version != KHOAI_VERSION ||
        header_.quant_type != KHOAI_QUANT_Q4_0 || header_.n_heads == 0 ||
        header_.n_kv_heads == 0 || header_.n_layers == 0 || header_.max_seq_len == 0 ||
        header_.d_model == 0 || header_.d_ff == 0 || header_.vocab_size <= 3 ||
        header_.d_model % header_.n_heads != 0 ||
        header_.n_heads % header_.n_kv_heads != 0 ||
        (header_.d_model / header_.n_heads) % 2 != 0 ||
        header_.d_model % Q4_BLOCK_SIZE != 0 || header_.d_ff % Q4_BLOCK_SIZE != 0) {
        std::fclose(f);
        return false;
    }

    const std::size_t d_model    = header_.d_model;
    const std::size_t n_layers   = header_.n_layers;
    const std::size_t n_heads    = header_.n_heads;
    const std::size_t n_kv_heads = header_.n_kv_heads;
    const std::size_t d_ff       = header_.d_ff;
    const std::size_t vocab_size = header_.vocab_size;
    const std::size_t max_seq    = header_.max_seq_len;
    const std::size_t head_dim   = d_model / n_heads;
    const std::size_t kv_dim     = n_kv_heads * head_dim;

    try {
        layers_.resize(n_layers);
        // 1. Đọc đúng thứ tự các vector RMSNorm như lúc Python xuất
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].attn_norm = read_f32_vector(f, d_model);
        }
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].ffn_norm = read_f32_vector(f, d_model);
        }
        final_norm_ = read_f32_vector(f, d_model);

        // 2. Đọc ma trận Embedding (chia sẻ trọng số với lớp Output)
        tok_embeddings_ = read_q4_matrix(f, vocab_size, d_model);

        // 3. Đọc trọng số từng tầng Transformer
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].wq = read_q4_matrix(f, n_heads * head_dim, d_model);
        }
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].wk = read_q4_matrix(f, kv_dim, d_model);
        }
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].wv = read_q4_matrix(f, kv_dim, d_model);
        }
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].wo = read_q4_matrix(f, d_model, n_heads * head_dim);
        }
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].w_gate = read_q4_matrix(f, d_ff, d_model);
        }
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].w_up = read_q4_matrix(f, d_ff, d_model);
        }
        for (std::size_t l = 0; l < n_layers; ++l) {
            layers_[l].w_down = read_q4_matrix(f, d_model, d_ff);
        }

        // 4. Cấp phát tĩnh vùng nhớ Activations & KV Cache trong StaticArena
        state_.x      = arena_.alloc<float>(d_model);
        state_.xb     = arena_.alloc<float>(d_model);
        state_.xb2    = arena_.alloc<float>(d_model);
        state_.hb     = arena_.alloc<float>(d_ff);
        state_.hb2    = arena_.alloc<float>(d_ff);
        state_.q      = arena_.alloc<float>(d_model);
        state_.k      = arena_.alloc<float>(kv_dim);
        state_.v      = arena_.alloc<float>(kv_dim);
        state_.att    = arena_.alloc<float>(n_heads * max_seq);
        state_.logits = arena_.alloc<float>(vocab_size);

        state_.key_cache   = arena_.alloc<float>(n_layers * max_seq * kv_dim);
        state_.value_cache = arena_.alloc<float>(n_layers * max_seq * kv_dim);

    } catch (...) {
        std::fclose(f);
        return false;
    }

    std::fclose(f);
    cached_tokens_ = 0;
    return true;
}

void KhoaiTransformer::reset_kv_cache() noexcept {
    cached_tokens_ = 0;
}

void KhoaiTransformer::keep_prefix_kv_cache(std::size_t prefix_tokens) {
    if (prefix_tokens > cached_tokens_) {
        throw std::out_of_range("prefix exceeds evaluated KV cache");
    }
    cached_tokens_ = prefix_tokens;
}

const float* KhoaiTransformer::forward(uint32_t token_id, std::size_t pos) {
    const std::size_t d_model    = header_.d_model;
    const std::size_t n_layers   = header_.n_layers;
    const std::size_t n_heads    = header_.n_heads;
    const std::size_t n_kv_heads = header_.n_kv_heads;
    const std::size_t d_ff       = header_.d_ff;
    const std::size_t max_seq    = header_.max_seq_len;
    const std::size_t head_dim   = d_model / n_heads;
    const std::size_t kv_dim     = n_kv_heads * head_dim;
    const std::size_t kv_mul     = n_heads / n_kv_heads;

    if (pos != cached_tokens_ || pos >= max_seq || !state_.x) {
        throw std::out_of_range("invalid KV cache position");
    }
    if (token_id >= header_.vocab_size) token_id = 3; // <|unk|>

    // 1. Lấy vector Embedding cho token hiện tại
    dequantize_row_q4_0(state_.x, tok_embeddings_, token_id);

    // 2. Chạy qua từng tầng Transformer
    for (std::size_t l = 0; l < n_layers; ++l) {
        const LayerWeights& w = layers_[l];

        // Attention RMSNorm
        rmsnorm(state_.xb, state_.x, w.attn_norm, d_model, 1e-6f);

        // Tính Q, K, V
        matmul_q4_0(state_.q, w.wq, state_.xb);
        matmul_q4_0(state_.k, w.wk, state_.xb);
        matmul_q4_0(state_.v, w.wv, state_.xb);

        // Áp dụng RoPE cho từng cặp chiều trong mỗi head
        for (std::size_t h = 0; h < n_heads; ++h) {
            float* q_head = state_.q + h * head_dim;
            for (std::size_t i = 0; i < head_dim; i += 2) {
                const float freq = 1.0f / std::pow(10000.0f, static_cast<float>(i) / static_cast<float>(head_dim));
                const float val = static_cast<float>(pos) * freq;
                const float fcr = std::cos(val);
                const float fci = std::sin(val);

                const float q0 = q_head[i];
                const float q1 = q_head[i + 1];
                q_head[i]     = q0 * fcr - q1 * fci;
                q_head[i + 1] = q0 * fci + q1 * fcr;
            }
        }

        for (std::size_t h = 0; h < n_kv_heads; ++h) {
            float* k_head = state_.k + h * head_dim;
            for (std::size_t i = 0; i < head_dim; i += 2) {
                const float freq = 1.0f / std::pow(10000.0f, static_cast<float>(i) / static_cast<float>(head_dim));
                const float val = static_cast<float>(pos) * freq;
                const float fcr = std::cos(val);
                const float fci = std::sin(val);

                const float k0 = k_head[i];
                const float k1 = k_head[i + 1];
                k_head[i]     = k0 * fcr - k1 * fci;
                k_head[i + 1] = k0 * fci + k1 * fcr;
            }
        }

        // Lưu K, V mới vào KV Cache của tầng l tại vị trí pos
        const std::size_t layer_cache_offset = l * max_seq * kv_dim;
        float* k_cache_pos = state_.key_cache + layer_cache_offset + pos * kv_dim;
        float* v_cache_pos = state_.value_cache + layer_cache_offset + pos * kv_dim;
        std::memcpy(k_cache_pos, state_.k, kv_dim * sizeof(float));
        std::memcpy(v_cache_pos, state_.v, kv_dim * sizeof(float));

        // Grouped-Query Attention (GQA)
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (std::size_t h = 0; h < n_heads; ++h) {
            const float* q_head = state_.q + h * head_dim;
            float* att_head = state_.att + h * max_seq;
            const std::size_t kv_head_idx = h / kv_mul;

            for (std::size_t t = 0; t <= pos; ++t) {
                const float* k_t = state_.key_cache + layer_cache_offset + t * kv_dim + kv_head_idx * head_dim;
                float score = 0.0f;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    score += q_head[i] * k_t[i];
                }
                att_head[t] = score * scale;
            }

            softmax(att_head, pos + 1);

            float* xb_head = state_.xb + h * head_dim;
            std::memset(xb_head, 0, head_dim * sizeof(float));
            for (std::size_t t = 0; t <= pos; ++t) {
                const float* v_t = state_.value_cache + layer_cache_offset + t * kv_dim + kv_head_idx * head_dim;
                const float a = att_head[t];
                for (std::size_t i = 0; i < head_dim; ++i) {
                    xb_head[i] += a * v_t[i];
                }
            }
        }

        // Chiếu đầu ra Wo và cộng kết nối tắt Residual
        matmul_q4_0(state_.xb2, w.wo, state_.xb);
        for (std::size_t i = 0; i < d_model; ++i) {
            state_.x[i] += state_.xb2[i];
        }

        // FFN RMSNorm + SwiGLU
        rmsnorm(state_.xb, state_.x, w.ffn_norm, d_model, 1e-6f);
        matmul_q4_0(state_.hb, w.w_gate, state_.xb);
        matmul_q4_0(state_.hb2, w.w_up, state_.xb);

        for (std::size_t i = 0; i < d_ff; ++i) {
            const float val = state_.hb[i];
            const float silu = val / (1.0f + std::exp(-val));
            state_.hb[i] = silu * state_.hb2[i];
        }

        matmul_q4_0(state_.xb, w.w_down, state_.hb);
        for (std::size_t i = 0; i < d_model; ++i) {
            state_.x[i] += state_.xb[i];
        }
    }

    // 3. Chuẩn hóa cuối và tính Logits (dùng chung trọng số tok_embeddings_)
    rmsnorm(state_.x, state_.x, final_norm_, d_model, 1e-6f);
    matmul_q4_0(state_.logits, tok_embeddings_, state_.x);

    ++cached_tokens_;
    return state_.logits;
}

} // namespace khoai
