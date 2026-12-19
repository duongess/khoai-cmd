#include "khoai_llm.h"
#include "rag_retriever.hpp"
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace {
std::optional<uint32_t> read_u32_le(const char* path, std::streamoff offset) {
    std::ifstream input(path, std::ios::binary);
    if (!input.seekg(offset)) return std::nullopt;
    unsigned char bytes[4]{};
    if (!input.read(reinterpret_cast<char*>(bytes), sizeof(bytes))) return std::nullopt;
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
           (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
}

void json_string(std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    std::cout << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') { std::cout << '\\' << char(c); continue; }
        if (c < 0x20) {
            std::cout << "\\u00" << hex[c >> 4] << hex[c & 0x0f];
            continue;
        }
        std::cout << char(c);
    }
    std::cout << '"';
}

int retrieve_only(int argc, char** argv) {
    std::size_t top_k = 5;
    bool json = false;
    bool domain_filter = true;
    bool intent_filter = true;
    bool soft = false;
    bool index_metadata = true;
    bool batch_jsonl = false;
    std::optional<std::string> batch_file;
    khoai::RetrievalConfig soft_config;
    std::optional<float> min_score_override;
    std::vector<std::string_view> positional;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--json") json = true;
        else if (arg == "--batch-jsonl") batch_jsonl = true;
        else if (arg == "--batch-file" && i + 1 < argc) {
            batch_jsonl = true;
            batch_file = argv[++i];
        }
        else if (arg == "--soft") soft = true;
        else if (arg == "--no-graph-metadata") index_metadata = false;
        else if ((arg == "--w-domain" || arg == "--w-intent" || arg == "--abs-floor" ||
                  arg == "--ratio") && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            const double parsed = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(parsed) || parsed < 0 ||
                (arg == "--ratio" && parsed > 1)) {
                std::cerr << "invalid soft retrieval parameter\n";
                return 2;
            }
            if (arg == "--w-domain") soft_config.w_domain = parsed;
            else if (arg == "--w-intent") soft_config.w_intent = parsed;
            else if (arg == "--abs-floor") soft_config.abs_floor = parsed;
            else soft_config.ratio = parsed;
        }
        else if (arg == "--no-domain-filter") domain_filter = false;
        else if (arg == "--no-intent-filter") intent_filter = false;
        else if (arg == "--min-score" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            const float parsed = std::strtof(value, &end);
            if (end == value || *end || !std::isfinite(parsed) || parsed < 0) {
                std::cerr << "invalid --min-score\n";
                return 2;
            }
            min_score_override = parsed;
        }
        else if (arg == "--top-k" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            errno = 0;
            const auto parsed = std::strtoull(value, &end, 10);
            if (end == value || *end || errno || parsed == 0 || parsed > UINT32_MAX) {
                std::cerr << "invalid --top-k\n";
                return 2;
            }
            top_k = static_cast<std::size_t>(parsed);
        } else if (arg.starts_with("--")) {
            std::cerr << "unknown retrieve-only option: " << arg << '\n';
            return 2;
        } else positional.push_back(arg);
    }
    if (!json || positional.size() != (batch_jsonl ? 1u : 2u)) {
        std::cerr << "usage: khoai_query --retrieve-only --top-k 5 --json "
                     "[--min-score N] [--no-domain-filter] [--no-intent-filter] GRAPH.kgraph QUERY\n";
        return 2;
    }
    float min_score = 16.0f;
    if (const char* value = min_score_override ? nullptr : std::getenv("KHOAI_MIN_SCORE")) {
        char* end = nullptr;
        min_score = std::strtof(value, &end);
        if (end == value || *end || !std::isfinite(min_score) || min_score < 0) {
            std::cerr << "invalid KHOAI_MIN_SCORE\n";
            return 2;
        }
    }
    if (min_score_override) min_score = *min_score_override;
    khoai::RagRetriever graph;
    if (!graph.load_graph(std::string(positional[0]))) {
        std::cerr << "failed to load graph\n";
        return 1;
    }
    graph.set_index_metadata(index_metadata);
    const auto emit = [&](std::string_view query) {
    const auto report = soft ? graph.diagnose_soft(std::string(query), soft_config) :
        graph.diagnose_retrieval(std::string(query), min_score, domain_filter, intent_filter);
    std::cout << std::setprecision(10) << "{\"query\":";
    json_string(query);
    std::cout << ",\"min_score\":" << report.min_score << ",\"top_score\":" << report.top_score
              << ",\"top_k\":" << top_k
              << ",\"threshold\":" << report.threshold
              << ",\"soft\":" << (soft ? "true" : "false")
              << ",\"index_metadata\":" << (index_metadata ? "true" : "false")
              << ",\"domain_filter\":" << (domain_filter ? "true" : "false")
              << ",\"intent_filter\":" << (intent_filter ? "true" : "false")
              << ",\"folded_query_tokens\":[";
    for (std::size_t i = 0; i < report.folded_query_tokens.size(); ++i) {
        if (i) std::cout << ',';
        json_string(report.folded_query_tokens[i]);
    }
    std::cout << "],\"selected_ids\":[";
    std::size_t emitted = 0;
    for (const auto& candidate : report.candidates) {
        if (candidate.reason != "accepted") continue;
        if (emitted == top_k) break;
        if (emitted++) std::cout << ',';
        json_string(candidate.id);
    }
    std::cout << "],\"candidates\":[";
    for (std::size_t i = 0; i < report.candidates.size(); ++i) {
        const auto& candidate = report.candidates[i];
        if (i) std::cout << ',';
        std::cout << "{\"id\":";
        json_string(candidate.id);
        std::cout << ",\"score\":" << candidate.score << ",\"bm25\":" << candidate.bm25
                  << ",\"domain_match\":" << (candidate.domain_match ? "true" : "false")
                  << ",\"intent_match\":" << (candidate.intent_match ? "true" : "false")
                  << ",\"reason\":";
        json_string(candidate.reason);
        std::cout << '}';
    }
    std::cout << "]}\n";
    };
    if (batch_jsonl) {
        std::string query;
        std::ifstream input;
        if (batch_file) {
            input.open(*batch_file);
            if (!input) { std::cerr << "failed to open batch file\n"; return 1; }
        }
        auto& source = batch_file ? static_cast<std::istream&>(input) : std::cin;
        while (std::getline(source, query)) emit(query);
    } else emit(positional[1]);
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--retrieve-only")
        return retrieve_only(argc, argv);
    if (argc < 5) {
        std::cerr << "usage: khoai_query MODEL.bin VOCAB.bin GRAPH.kgraph QUERY [SYSTEM_PROMPT]\n"
                  << "   or: khoai_query --retrieve-only --top-k 5 --json "
                     "[--min-score N] [--no-domain-filter] [--no-intent-filter] GRAPH.kgraph QUERY\n";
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
