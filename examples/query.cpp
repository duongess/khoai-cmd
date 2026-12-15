#include "khoai_llm.h"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <sys/resource.h>

namespace {
std::optional<uint32_t> read_u32_le(const char* path, std::streamoff offset) {
    std::ifstream input(path, std::ios::binary);
    if (!input.seekg(offset)) return std::nullopt;
    unsigned char bytes[4]{};
    if (!input.read(reinterpret_cast<char*>(bytes), sizeof(bytes))) return std::nullopt;
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
           (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
}
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: khoai_query MODEL.bin VOCAB.bin GRAPH.kgraph QUERY [SYSTEM_PROMPT]\n";
        return 2;
    }
    khoai_engine* engine = khoai_engine_create(0);
    if (!engine) {
        std::cerr << "failed to create engine\n";
        return 1;
    }
    if (khoai_load_model(engine, argv[1], argv[2]) != 0) {
        const auto model_vocab = read_u32_le(argv[1], 8);
        const auto file_vocab = read_u32_le(argv[2], 4);
        if (model_vocab && file_vocab && *model_vocab != *file_vocab) {
            std::cerr << "model vocabulary has " << *model_vocab << " tokens; vocabulary file has "
                      << *file_vocab << ". Use matching files.\n";
        } else {
            std::cerr << "failed to load model or vocabulary\n";
        }
        khoai_engine_free(engine);
        return 1;
    }
    if (khoai_load_graph_rag(engine, argv[3]) != 0) {
        std::cerr << "failed to load graph\n";
        khoai_engine_free(engine);
        return 1;
    }
    if (khoai_set_system_prompt(engine, argc > 5 ? argv[5] : "") != 0) {
        std::cerr << "failed to set system prompt\n";
        khoai_engine_free(engine);
        return 1;
    }
    khoai_reset_session(engine);
    char output[16384] = {};
    const khoai_generation_config config{128, 0.7f, 0.9f, 1.1f, nullptr, 0, 3, 2, 0.5f, 12, nullptr, 0};
    const int result = khoai_query(engine, argv[4], &config, output, sizeof(output));
    if (result == 0) std::cout << output << '\n';
    else std::cerr << "query failed\n";
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
    std::cerr << "peak RSS: " << usage.ru_maxrss / (1024.0 * 1024.0) << " MiB\n";
#else
    std::cerr << "peak RSS: " << usage.ru_maxrss / 1024.0 << " MiB\n";
#endif
    khoai_engine_free(engine);
    return result == 0 ? 0 : 1;
}
