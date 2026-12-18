#include "khoai_llm.h"
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
    size_t arena_bytes = 0; // Zero preserves the C ABI's 420 MiB default.
    if (const char* value = std::getenv("KHOAI_ARENA_MB")) {
        char* end = nullptr;
        errno = 0;
        const auto mb = std::strtoul(value, &end, 10);
        if (end == value || *end || errno || mb == 0 || mb > 1920) {
            std::cerr << "invalid KHOAI_ARENA_MB (expected 1..1920)\n";
            return 2;
        }
        arena_bytes = static_cast<size_t>(mb) * 1024 * 1024;
    }
    khoai_engine* engine = khoai_engine_create(arena_bytes);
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
    const char* env_prompt = std::getenv("KHOAI_SYSTEM_PROMPT");
    if (khoai_set_system_prompt(engine, argc > 5 ? argv[5] : (env_prompt ? env_prompt : "")) != 0) {
        std::cerr << "failed to set system prompt\n";
        khoai_engine_free(engine);
        return 1;
    }
    khoai_reset_session(engine);
    char output[16384] = {};
    khoai_generation_config config{128, 0.0f, 0.9f, 1.1f, nullptr, 0, 3, 2, 16.0f, 1, nullptr, 0};
    if (const char* value = std::getenv("KHOAI_REPEAT_PENALTY")) {
        char* end = nullptr;
        config.repeat_penalty = std::strtof(value, &end);
        if (end == value || *end || !std::isfinite(config.repeat_penalty) || config.repeat_penalty < 1) {
            std::cerr << "invalid KHOAI_REPEAT_PENALTY\n";
            khoai_engine_free(engine);
            return 2;
        }
    }
    if (const char* value = std::getenv("KHOAI_TEMPERATURE")) {
        char* end = nullptr;
        config.temperature = std::strtof(value, &end);
        if (end == value || *end || !std::isfinite(config.temperature)) {
            std::cerr << "invalid KHOAI_TEMPERATURE\n";
            khoai_engine_free(engine);
            return 2;
        }
    }
    if (const char* value = std::getenv("KHOAI_MAX_TOKENS")) {
        char* end = nullptr;
        errno = 0;
        const auto count = std::strtoul(value, &end, 10);
        if (end == value || *end || errno || count == 0 || count > UINT32_MAX) {
            std::cerr << "invalid KHOAI_MAX_TOKENS\n";
            khoai_engine_free(engine);
            return 2;
        }
        config.max_tokens = static_cast<uint32_t>(count);
    }
    if (const char* value = std::getenv("KHOAI_CONTEXT_NODES")) {
        char* end = nullptr;
        errno = 0;
        const auto count = std::strtoul(value, &end, 10);
        if (end == value || *end || errno || count > UINT32_MAX) {
            std::cerr << "invalid KHOAI_CONTEXT_NODES\n";
            khoai_engine_free(engine);
            return 2;
        }
        config.max_context_nodes = static_cast<uint32_t>(count);
    }
    if (const char* value = std::getenv("KHOAI_MIN_SCORE")) {
        char* end = nullptr;
        config.min_score = std::strtof(value, &end);
        if (end == value || *end || !std::isfinite(config.min_score) || config.min_score < 0) {
            std::cerr << "invalid KHOAI_MIN_SCORE\n";
            khoai_engine_free(engine);
            return 2;
        }
    }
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
