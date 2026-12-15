#include "arena.hpp"
#include "model.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <unistd.h>

namespace {
void matrix(std::FILE* file, int rows, bool identity) {
    for (int row = 0; row < rows; ++row) {
        khoai::BlockQ4_0 block{};
        block.scale_fp16 = 0x3c00;
        for (auto& byte : block.qs) byte = 0x88;
        if (identity) {
            const int index = row % 32;
            auto& byte = block.qs[index / 2];
            byte |= static_cast<unsigned char>((index % 2) ? 0x10 : 0x01);
        }
        std::fwrite(&block, sizeof(block), 1, file);
    }
}
}

int main() {
    char path[] = "/tmp/khoai_rope_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    std::FILE* file = fdopen(fd, "wb");
    if (!file) { close(fd); unlink(path); return 1; }
    khoai::ModelHeader header{};
    header.magic = khoai::KHOAI_MAGIC;
    header.version = khoai::KHOAI_VERSION;
    header.vocab_size = 32;
    header.d_model = 32;
    header.n_layers = 1;
    header.n_heads = 4;
    header.n_kv_heads = 2;
    header.d_ff = 32;
    header.max_seq_len = 8;
    header.quant_type = khoai::KHOAI_QUANT_Q4_0;
    std::fwrite(&header, sizeof(header), 1, file);
    std::array<float, 32> norm{};
    norm.fill(1.0f);
    for (int i = 0; i < 3; ++i) std::fwrite(norm.data(), sizeof(float), norm.size(), file);
    matrix(file, 32, true); // embeddings
    matrix(file, 32, true); // wq
    matrix(file, 16, true); // wk
    matrix(file, 16, true); // wv
    matrix(file, 32, true); // wo
    matrix(file, 32, false); // gate
    matrix(file, 32, false); // up
    matrix(file, 32, false); // down
    const bool wrote = std::fclose(file) == 0;
    if (!wrote) { unlink(path); return 1; }

    int result = 0;
    try {
        khoai::StaticArena arena(1 << 20);
        khoai::KhoaiTransformer model(arena);
        if (!model.load_weights(path)) result = 1;
        if (!result) {
            model.forward(4, 0);
            const float* logits = model.forward(5, 1);
            std::array<float, 32> expected{};
            for (int i = 0; i < 32; ++i) expected[i] = logits[i];
            model.keep_prefix_kv_cache(1);
            logits = model.forward(5, 1);
            for (int i = 0; i < 32; ++i)
                if (!std::isfinite(logits[i]) || std::fabs(logits[i] - expected[i]) > 1e-5f) result = 1;
            model.reset_kv_cache();
            if (model.cached_tokens() != 0) result = 1;
            model.forward(4, 0);
            logits = model.forward(5, 1);
            for (int i = 0; i < 32; ++i)
                if (std::fabs(logits[i] - expected[i]) > 1e-5f) result = 1;
            try { model.keep_prefix_kv_cache(3); result = 1; }
            catch (const std::out_of_range&) {}
        }
    } catch (...) { result = 1; }
    unlink(path);
    return result;
}
