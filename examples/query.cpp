#include "khoai_llm.h"
#include "rag_retriever.hpp"
#include <algorithm>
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
#include <unordered_set>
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

std::optional<std::string> json_field(std::string_view line, std::string_view name) {
    const std::string key = "\"" + std::string(name) + "\"";
    auto position = line.find(key);
    if (position == std::string_view::npos) return std::nullopt;
    position = line.find(':', position + key.size());
    if (position == std::string_view::npos) return std::nullopt;
    position = line.find_first_not_of(" \t", position + 1);
    if (position == std::string_view::npos || line[position++] != '"') return std::nullopt;
    std::string value;
    while (position < line.size()) {
        char c = line[position++];
        if (c == '"') return value;
        if (c != '\\') { value += c; continue; }
        if (position == line.size()) return std::nullopt;
        c = line[position++];
        switch (c) {
            case '"': case '\\': case '/': value += c; break;
            case 'b': value += '\b'; break;
            case 'f': value += '\f'; break;
            case 'n': value += '\n'; break;
            case 'r': value += '\r'; break;
            case 't': value += '\t'; break;
            case 'u': {
                if (position + 4 > line.size()) return std::nullopt;
                uint32_t codepoint = 0;
                for (int i = 0; i < 4; ++i) {
                    const char digit = line[position++];
                    codepoint <<= 4;
                    if (digit >= '0' && digit <= '9') codepoint += digit - '0';
                    else if (digit >= 'a' && digit <= 'f') codepoint += digit - 'a' + 10;
                    else if (digit >= 'A' && digit <= 'F') codepoint += digit - 'A' + 10;
                    else return std::nullopt;
                }
                if (codepoint >= 0xd800 && codepoint <= 0xdfff) return std::nullopt;
                if (codepoint < 0x80) value += char(codepoint);
                else if (codepoint < 0x800) {
                    value += char(0xc0 | (codepoint >> 6));
                    value += char(0x80 | (codepoint & 0x3f));
                } else {
                    value += char(0xe0 | (codepoint >> 12));
                    value += char(0x80 | ((codepoint >> 6) & 0x3f));
                    value += char(0x80 | (codepoint & 0x3f));
                }
                break;
            }
            default: return std::nullopt;
        }
    }
    return std::nullopt;
}

std::optional<std::vector<khoai::SeedDocument>> read_seeds(const std::string& path) {
    std::ifstream input(path);
    if (!input) return std::nullopt;
    std::vector<khoai::SeedDocument> documents;
    std::unordered_set<std::string> seed_ids;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        auto seed_id = json_field(line, "seed_id");
        auto node_id = json_field(line, "node_id");
        auto text = json_field(line, "text");
        if (!seed_id || seed_id->empty() || !seed_ids.insert(*seed_id).second ||
            !node_id || node_id->empty() || !text || text->empty()) return std::nullopt;
        documents.push_back({std::move(*node_id), std::move(*text)});
    }
    if (!input.eof()) return std::nullopt;
    return documents;
}

int print_prompt(int argc, char** argv) {
    std::string system, context, command_template, query, target;
    bool has_template = false, has_query = false, has_target = false;
    for (int i = 2; i < argc; ++i) {
        if (i + 1 >= argc) {
            std::cerr << "--print-prompt expects field/value pairs\n";
            return 2;
        }
        const std::string_view field(argv[i++]);
        const std::string value(argv[i]);
        if (field == "--system") system = value;
        else if (field == "--context") context = value;
        else if (field == "--template") { command_template = value; has_template = true; }
        else if (field == "--query") { query = value; has_query = true; }
        else if (field == "--target") { target = value; has_target = true; }
        else { std::cerr << "unknown prompt field: " << field << '\n'; return 2; }
    }
    if (!has_template || command_template.empty() || !has_query || query.empty() ||
        (has_target && target.empty())) {
        std::cerr << "--print-prompt requires nonempty --template and --query; --target must be nonempty when supplied\n";
        return 2;
    }
    std::string output;
    if (!system.empty()) output += system + "\n";
    if (!context.empty()) output += "<|context|>" + context;
    output += "<|template|>" + command_template + "<|query|>" + query + "<|response|>";
    if (has_target) output += target + "<|eos|>";
    std::cout.write(output.data(), static_cast<std::streamsize>(output.size()));
    return std::cout ? 0 : 1;
}

int retrieve_only(int argc, char** argv) {
    std::size_t top_k = 5;
    bool json = false;
    bool domain_filter = true;
    bool intent_filter = true;
    bool soft = false;
    bool scoring_mode_explicit = false;
    bool index_metadata = true;
    bool no_seeds = false;
    khoai::SeedIndexMode seed_mode = khoai::SeedIndexMode::concat;
    std::optional<std::string> seed_path;
    double seed_weight = 1.0;
    bool seed_options_supplied = false;
    bool batch_jsonl = false;
    bool eval_batch = false;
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
        else if (arg == "--eval-batch-file" && i + 1 < argc) {
            batch_jsonl = true;
            eval_batch = true;
            batch_file = argv[++i];
        }
        else if (arg == "--soft") { soft = true; scoring_mode_explicit = true; }
        else if (arg == "--legacy") { soft = false; scoring_mode_explicit = true; }
        else if (arg == "--no-graph-metadata") index_metadata = false;
        else if (arg == "--no-seeds") no_seeds = true;
        else if (arg == "--index-seeds" && i + 1 < argc) seed_path = argv[++i];
        else if (arg == "--seed-mode" && i + 1 < argc) {
            seed_options_supplied = true;
            const std::string_view mode(argv[++i]);
            if (mode == "concat") seed_mode = khoai::SeedIndexMode::concat;
            else if (mode == "per-seed") seed_mode = khoai::SeedIndexMode::per_seed;
            else { std::cerr << "invalid --seed-mode\n"; return 2; }
        }
        else if (arg == "--w-seed" && i + 1 < argc) {
            seed_options_supplied = true;
            char* end = nullptr;
            const char* value = argv[++i];
            seed_weight = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(seed_weight) || seed_weight < 0) {
                std::cerr << "invalid --w-seed\n"; return 2;
            }
        }
        else if ((arg == "--w-domain" || arg == "--w-intent" || arg == "--abs-floor" ||
                  arg == "--ratio" || arg == "--w-tool" || arg == "--w-text" ||
                  arg == "--w-field-seed" || arg == "--seed-cap" ||
                  arg == "--other-tool-factor") && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            const double parsed = std::strtod(value, &end);
            if (end == value || *end || !std::isfinite(parsed) || parsed < 0 ||
                ((arg == "--ratio" || arg == "--other-tool-factor") && parsed > 1)) {
                std::cerr << "invalid soft retrieval parameter\n";
                return 2;
            }
            if (arg == "--w-domain") soft_config.w_domain = parsed;
            else if (arg == "--w-intent") soft_config.w_intent = parsed;
            else if (arg == "--abs-floor") soft_config.abs_floor = parsed;
            else if (arg == "--ratio") soft_config.ratio = parsed;
            else if (arg == "--w-tool") soft_config.w_tool = parsed;
            else if (arg == "--w-text") soft_config.w_text = parsed;
            else if (arg == "--w-field-seed") soft_config.w_seed = parsed;
            else if (arg == "--seed-cap") soft_config.seed_cap = parsed;
            else soft_config.other_tool_factor = parsed;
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
                     "[--soft|--legacy] [--no-seeds] [--other-tool-factor 0..1] "
                     "[--min-score N] [--no-domain-filter] [--no-intent-filter] GRAPH.kgraph QUERY\n";
        return 2;
    }
    if (!seed_path && seed_options_supplied) {
        std::cerr << "--seed-mode and --w-seed require --index-seeds\n";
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
    if (!scoring_mode_explicit && graph.graph_version() >= 3) soft = true;
    graph.set_index_metadata(index_metadata);
    if (no_seeds && !graph.set_seed_documents({}, khoai::SeedIndexMode::none, 0)) {
        std::cerr << "failed to disable embedded seeds\n"; return 1;
    }
    if (seed_path) {
        auto seeds = read_seeds(*seed_path);
        if (!seeds || !graph.set_seed_documents(*seeds, seed_mode, seed_weight)) {
            std::cerr << "invalid seed index\n";
            return 1;
        }
    }
    const auto emit = [&](std::string_view query, std::string_view gold = {}) {
    const auto report = soft ? graph.diagnose_soft(std::string(query), soft_config) :
        graph.diagnose_retrieval(std::string(query), min_score, domain_filter, intent_filter);
    std::cout << std::setprecision(10) << "{\"query\":";
    json_string(query);
    std::cout << ",\"min_score\":" << report.min_score << ",\"top_score\":" << report.top_score
              << ",\"top_k\":" << top_k
              << ",\"threshold\":" << report.threshold
              << ",\"soft\":" << (soft ? "true" : "false")
              << ",\"index_metadata\":" << (index_metadata ? "true" : "false")
              << ",\"graph_version\":" << graph.graph_version()
              << ",\"seed_mode\":\"" << (!seed_path ? (no_seeds || graph.graph_version() < 3 ? "none" : "embedded") :
                    seed_mode == khoai::SeedIndexMode::concat ? "concat" : "per-seed") << "\""
              << ",\"w_seed\":" << (seed_path ? seed_weight : 0.0)
              << ",\"domain_filter\":" << (domain_filter ? "true" : "false")
              << ",\"intent_filter\":" << (intent_filter ? "true" : "false")
              << ",\"folded_query_tokens\":[";
    for (std::size_t i = 0; i < report.folded_query_tokens.size(); ++i) {
        if (i) std::cout << ',';
        json_string(report.folded_query_tokens[i]);
    }
    std::cout << "],\"mentioned_tools\":[";
    for (std::size_t i = 0; i < report.mentioned_tools.size(); ++i) {
        if (i) std::cout << ',';
        json_string(report.mentioned_tools[i]);
    }
    std::cout << "],\"selected_ids\":[";
    std::size_t emitted = 0;
    for (const auto& candidate : report.candidates) {
        if (candidate.reason != "accepted") continue;
        if (emitted == top_k) break;
        if (emitted++) std::cout << ',';
        json_string(candidate.id);
    }
    if (!eval_batch) {
        std::cout << "],\"selected\":[";
        std::size_t selected_count = 0;
        for (const auto& candidate : report.candidates) {
            if (candidate.reason != "accepted" || selected_count == top_k) continue;
            if (selected_count++) std::cout << ',';
            std::cout << "{\"id\":";
            json_string(candidate.id);
            std::cout << ",\"score\":" << candidate.score << ",\"template\":";
            json_string(candidate.command_template);
            std::cout << ",\"slots\":" << candidate.slots << ",\"summary\":";
            json_string(candidate.summary);
            std::cout << '}';
        }
    }
    if (eval_batch) {
        double gold_bm25 = -1;
        for (const auto& candidate : report.candidates) {
            std::size_t begin = 0;
            while (begin < gold.size()) {
                const auto end = gold.find(',', begin);
                if (candidate.id == gold.substr(begin, end == std::string_view::npos ?
                        gold.size() - begin : end - begin))
                    gold_bm25 = std::max(gold_bm25, candidate.bm25);
                if (end == std::string_view::npos) break;
                begin = end + 1;
            }
        }
        std::cout << "],\"gold_bm25\":" << gold_bm25;
    } else {
        std::cout << "],\"candidates\":[";
        for (std::size_t i = 0; i < report.candidates.size(); ++i) {
            const auto& candidate = report.candidates[i];
            if (i) std::cout << ',';
            std::cout << "{\"id\":";
            json_string(candidate.id);
            std::cout << ",\"score\":" << candidate.score << ",\"bm25\":" << candidate.bm25
                      << ",\"domain_match\":" << (candidate.domain_match ? "true" : "false")
                      << ",\"intent_match\":" << (candidate.intent_match ? "true" : "false")
                      << ",\"tool_mention\":" << (candidate.tool_mention ? "true" : "false")
                      << ",\"template\":";
            json_string(candidate.command_template);
            std::cout << ",\"slots\":" << candidate.slots << ",\"summary\":";
            json_string(candidate.summary);
            std::cout << ",\"reason\":";
            json_string(candidate.reason);
            std::cout << '}';
        }
        std::cout << ']';
    }
    std::cout << "}\n";
    };
    if (batch_jsonl) {
        std::string query;
        std::ifstream input;
        if (batch_file) {
            input.open(*batch_file);
            if (!input) { std::cerr << "failed to open batch file\n"; return 1; }
        }
        auto& source = batch_file ? static_cast<std::istream&>(input) : std::cin;
        while (std::getline(source, query)) {
            if (eval_batch) {
                const auto gold = json_field(query, "gold");
                const auto eval_query = json_field(query, "query");
                if (!gold || gold->empty() || !eval_query) {
                    std::cerr << "invalid evaluation batch row\n";
                    return 2;
                }
                emit(*eval_query, *gold);
            } else emit(query);
        }
    } else emit(positional[1]);
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--print-prompt")
        return print_prompt(argc, argv);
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
