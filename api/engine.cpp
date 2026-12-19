#include "khoai_llm.h"
#include "arena.hpp"
#include "emend_reporter.hpp"
#include "model.hpp"
#include "rag_retriever.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct khoai_engine {
    explicit khoai_engine(std::size_t bytes) : arena(bytes) {
        const auto enabled = [](const char* name) {
            const char* value = std::getenv(name);
            return value && (std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0);
        };
        add_bos = enabled("KHOAI_ADD_BOS");
        debug = enabled("KHOAI_QUERY_DEBUG");
        debug_rag = enabled("KHOAI_DEBUG_RAG");
        stop_repeat_lines = enabled("KHOAI_STOP_REPEAT_LINES");
    }
    khoai::StaticArena arena;
    khoai::BPETokenizer tokenizer;
    std::unique_ptr<khoai::KhoaiTransformer> model;
    khoai::RagRetriever rag;
    std::string system_prompt;
    std::vector<uint32_t> prefix;
    std::vector<uint32_t> generated;
    std::vector<std::pair<float, uint32_t>> candidates;
    std::mt19937 rng{std::random_device{}()};
    bool graph_loaded = false;
    bool prefix_ready = false;
    bool add_bos = false;
    bool debug = false;
    bool debug_rag = false;
    bool stop_repeat_lines = false;
};

namespace {
std::optional<std::size_t> repeated_command_start(std::string_view output) {
    std::string_view previous;
    std::size_t begin = 0;
    while (begin < output.size()) {
        const auto end = output.find('\n', begin);
        const auto line = output.substr(begin, end == std::string_view::npos ? output.size() - begin : end - begin);
        if ((line.starts_with("[CMD]") || line.starts_with("[CHAIN]")) && line == previous)
            return begin;
        previous = line;
        if (end == std::string_view::npos) break;
        begin = end + 1;
    }
    return std::nullopt;
}

bool append_piece(char* output, std::size_t capacity, std::size_t& used,
                  bool& at_start, std::string_view piece) {
    if (piece.starts_with("<|") && piece.ends_with("|>")) return true;
    const bool leading_metaspace = at_start && piece.starts_with("\xE2\x96\x81");
    const std::size_t begin = leading_metaspace ? 3 : 0;
    at_start = false;
    std::size_t required = 0;
    for (std::size_t i = begin; i < piece.size(); ++i) {
        if (i + 2 < piece.size() && static_cast<unsigned char>(piece[i]) == 0xe2 &&
            static_cast<unsigned char>(piece[i + 1]) == 0x96 &&
            static_cast<unsigned char>(piece[i + 2]) == 0x81) i += 2;
        ++required;
    }
    if (required >= capacity - used) return false;
    for (std::size_t i = begin; i < piece.size(); ++i) {
        const bool metaspace = i + 2 < piece.size() &&
            static_cast<unsigned char>(piece[i]) == 0xe2 &&
            static_cast<unsigned char>(piece[i + 1]) == 0x96 &&
            static_cast<unsigned char>(piece[i + 2]) == 0x81;
        output[used++] = metaspace ? ' ' : piece[i];
        if (metaspace) i += 2;
    }
    output[used] = '\0';
    return true;
}
std::optional<uint32_t> sample(khoai_engine& engine, const float* logits, const khoai_generation_config& cfg) {
    auto& values = engine.candidates;
    const std::size_t vocab = values.size();
    float maximum = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        float value = logits[i];
        if (!std::isfinite(value)) return std::nullopt;
        if (cfg.repeat_penalty > 1 &&
            std::find(engine.generated.begin(), engine.generated.end(), uint32_t(i)) != engine.generated.end()) {
            value = value < 0 ? value * cfg.repeat_penalty : value / cfg.repeat_penalty;
        }
        if (!std::isfinite(value)) return std::nullopt;
        values[i] = {value, uint32_t(i)};
        maximum = std::max(maximum, value);
    }
    if (cfg.temperature <= 0) {
        return std::max_element(values.begin(), values.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; })->second;
    }
    float sum = 0;
    for (auto& candidate : values) {
        candidate.first = std::exp((candidate.first - maximum) / cfg.temperature);
        sum += candidate.first;
    }
    if (!std::isfinite(sum) || !(sum > 0)) return std::nullopt;
    std::sort(values.begin(), values.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    float cutoff = 0;
    std::size_t kept = 0;
    const float top_p = std::clamp(cfg.top_p, 0.0001f, 1.0f);
    do { cutoff += values[kept++].first; } while (kept < vocab && cutoff / sum < top_p);
    std::uniform_real_distribution<float> draw(0, cutoff);
    float target = draw(engine.rng);
    for (std::size_t i = 0; i < kept; ++i) {
        target -= values[i].first;
        if (target <= 0) return values[i].second;
    }
    return values[kept - 1].second;
}
}

extern "C" {
const char* khoai_version(void) { return KHOAI_LLM_VERSION; }
khoai_engine* khoai_engine_create(size_t arena_bytes) {
    try { return new khoai_engine(arena_bytes ? arena_bytes : 420ULL * 1024ULL * 1024ULL); }
    catch (const std::exception& exc) { KHOAI_REPORT_ERROR("std::exception", exc.what()); return nullptr; }
    catch (...) { KHOAI_REPORT_ERROR("unknown", "engine creation failed"); return nullptr; }
}
int khoai_load_model(khoai_engine* engine, const char* model_path, const char* vocab_path) {
    if (!engine || !model_path || !vocab_path || engine->model) return -1;
    const auto mark = engine->arena.mark();
    try {
        if (!engine->tokenizer.load(vocab_path)) {
            KHOAI_REPORT_ERROR("ModelLoadError", "failed to load vocabulary");
            return -1;
        }
        auto model = std::make_unique<khoai::KhoaiTransformer>(engine->arena);
        if (!model->load_weights(model_path)) {
            KHOAI_REPORT_ERROR("ModelLoadError", "failed to load model weights");
            engine->arena.rewind(mark);
            return -1;
        }
        if (engine->tokenizer.vocab_size() != model->config().vocab_size) {
            KHOAI_REPORT_ERROR("ModelLoadError", "model and vocabulary sizes differ");
            engine->arena.rewind(mark); return -1;
        }
        engine->candidates.resize(model->config().vocab_size);
        engine->generated.reserve(model->config().max_seq_len);
        engine->model = std::move(model);
        engine->prefix = engine->tokenizer.encode("", engine->add_bos);
        return 0;
    } catch (const std::exception& exc) {
        KHOAI_REPORT_ERROR("std::exception", exc.what());
        engine->arena.rewind(mark); return -1;
    } catch (...) {
        KHOAI_REPORT_ERROR("unknown", "model load failed");
        engine->arena.rewind(mark); return -1;
    }
}
int khoai_load_graph_rag(khoai_engine* engine, const char* graph_path) {
    if (!engine || !graph_path) return -1;
    try {
        engine->graph_loaded = engine->rag.load_graph(graph_path);
        if (!engine->graph_loaded) KHOAI_REPORT_ERROR("GraphLoadError", "failed to load graph");
        return engine->graph_loaded ? 0 : -1;
    } catch (const std::exception& exc) {
        KHOAI_REPORT_ERROR("std::exception", exc.what());
        engine->graph_loaded = false; return -1;
    } catch (...) {
        KHOAI_REPORT_ERROR("unknown", "graph load failed");
        engine->graph_loaded = false; return -1;
    }
}
int khoai_set_system_prompt(khoai_engine* engine, const char* prompt) {
    if (!engine || !engine->model || !prompt) return -1;
    try {
        std::string proposed(prompt);
        auto prefix = engine->tokenizer.encode(proposed.empty() ? "" : proposed + "\n", engine->add_bos);
        if (prefix.size() >= engine->model->config().max_seq_len) return -1;
        engine->system_prompt = std::move(proposed);
        engine->prefix = std::move(prefix);
        engine->model->reset_kv_cache();
        engine->prefix_ready = false;
        return 0;
    } catch (const std::exception& exc) {
        KHOAI_REPORT_ERROR("std::exception", exc.what()); return -1;
    } catch (...) {
        KHOAI_REPORT_ERROR("unknown", "system prompt setup failed"); return -1;
    }
}
int khoai_query(khoai_engine* engine, const char* query,
                const khoai_generation_config* config, char* output, size_t output_capacity) {
    if (!engine || !engine->model || !query || !output || output_capacity == 0) return -1;
    output[0] = '\0';
    const khoai_generation_config defaults{128, 0.0f, 0.9f, 1.1f, nullptr, 0, 3, 2, 16.0f, 1, nullptr, 0};
    const auto& cfg = config ? *config : defaults;
    if ((cfg.stop_token_count && !cfg.stop_tokens) ||
        (cfg.allowed_edge_type_count && !cfg.allowed_edge_types) ||
        !std::isfinite(cfg.temperature) || cfg.temperature < 0 ||
        !std::isfinite(cfg.top_p) || cfg.top_p <= 0 || cfg.top_p > 1 ||
        !std::isfinite(cfg.repeat_penalty) || cfg.repeat_penalty < 1 ||
        !std::isfinite(cfg.min_score) || cfg.min_score < 0) return -1;
    try {
        auto& model = *engine->model;
        if (!engine->prefix_ready) {
            model.reset_kv_cache();
            for (auto token : engine->prefix) model.forward(token, model.cached_tokens());
            engine->prefix_ready = true;
        } else {
            model.keep_prefix_kv_cache(engine->prefix.size());
        }
        const std::size_t max_seq = model.config().max_seq_len;
        std::string query_text(query);
        std::string cwd_context;
        if (query_text.starts_with("CWD: ")) {
            const auto newline = query_text.find('\n');
            if (newline != std::string::npos && newline + 1 < query_text.size()) {
                cwd_context = query_text.substr(0, newline);
                query_text.erase(0, newline + 1);
            }
        }
        const auto render_user_prompt = [&](const std::string& context,
                                            const std::string& command_template) {
            return (context.empty() ? "" : "<|context|>" + context) +
                   (command_template.empty() ? "" : "<|template|>" + command_template) +
                   "<|query|>" + query_text + "<|response|>";
        };
        if (engine->prefix.size() + engine->tokenizer.encode(render_user_prompt("", ""), false).size()
            >= max_seq) return -1;
        std::string context_text = cwd_context;
        std::string command_template;
        std::size_t context_total = 0;
        bool context_clipped = false;
        bool has_rag_node = false;
        if (engine->graph_loaded) {
            khoai::RetrievalConfig retrieval;
            retrieval.top_k = cfg.top_k;
            retrieval.max_hops = cfg.max_hops;
            retrieval.min_score = cfg.min_score;
            retrieval.max_nodes = cfg.max_context_nodes;
            const auto setting = [](const char* name, double fallback) {
                const char* value = std::getenv(name);
                if (!value) return fallback;
                char* end = nullptr;
                const double parsed = std::strtod(value, &end);
                return end != value && !*end && std::isfinite(parsed) && parsed >= 0 ? parsed : fallback;
            };
            retrieval.soft = std::getenv("KHOAI_RAG_LEGACY") == nullptr;
            retrieval.w_domain = setting("KHOAI_W_DOMAIN", retrieval.w_domain);
            retrieval.w_intent = setting("KHOAI_W_INTENT", retrieval.w_intent);
            retrieval.abs_floor = setting("KHOAI_ABS_FLOOR", retrieval.abs_floor);
            retrieval.ratio = setting("KHOAI_SCORE_RATIO", retrieval.ratio);
            engine->rag.set_index_metadata(std::getenv("KHOAI_NO_GRAPH_METADATA") == nullptr);
            for (std::size_t i = 0; i < cfg.allowed_edge_type_count; ++i) {
                if (!cfg.allowed_edge_types[i]) return -1;
                retrieval.allowed_edge_types.emplace_back(cfg.allowed_edge_types[i]);
            }
            std::vector<khoai::RetrievedNode> retrieved;
            engine->rag.retrieve_context(query_text, retrieval, &retrieved, true);
            if (!retrieved.empty()) {
                command_template = retrieved.front().command_template;
                const std::string heading = "Tham khảo tác vụ liên quan (không phải đáp án):\n";
                std::string all_context = cwd_context.empty() ? heading : cwd_context + "\n" + heading;
                for (const auto& node : retrieved)
                    all_context += "- " + node.id + ": " + node.label + "\n";
                context_total = engine->tokenizer.encode("<|context|>" + all_context, false).size();
                std::string rag_context;
                for (const auto& node : retrieved) {
                    const std::string candidate = (rag_context.empty() ? heading : rag_context) +
                                                  "- " + node.id + ": " + node.label + "\n";
                    const std::string candidate_context = cwd_context.empty() ? candidate :
                                                          cwd_context + "\n" + candidate;
                    const auto encoded = engine->tokenizer.encode(
                        render_user_prompt(candidate_context, command_template), false);
                    if (engine->prefix.size() + encoded.size() >= max_seq) {
                        context_clipped = true;
                        break;
                    }
                    rag_context = candidate;
                    context_text = candidate_context;
                    has_rag_node = true;
                    if (engine->debug_rag)
                        std::fprintf(stderr, "[rag] node=%s score=%.3f label=%s\n",
                                     node.id.c_str(), node.score, node.label.c_str());
                }
                if (rag_context.empty()) context_clipped = true;
            }
        }
        const std::string user_prompt = render_user_prompt(context_text, command_template);
        auto tokens = engine->tokenizer.encode(user_prompt, false);
        if (engine->prefix.size() + tokens.size() >= max_seq || tokens.empty()) return -1;
        const std::size_t user_tokens = engine->tokenizer.encode(
            render_user_prompt("", command_template), false).size();
        const std::size_t context_tokens = tokens.size() - user_tokens;
        if (context_total == 0) context_total = context_tokens;
        if (engine->debug_rag) {
            if (!has_rag_node) std::fprintf(stderr, "[rag] nodes=none\n");
            const std::string prompt = (engine->system_prompt.empty() ? "" : engine->system_prompt + "\n") +
                                       user_prompt;
            std::fprintf(stderr, "[rag] prompt_begin\n%s\n[rag] prompt_end\n", prompt.c_str());
        }
        if (engine->debug) std::fprintf(stderr,
            "[khoai] prompt prefix=%zu context=%zu/%zu user=%zu total=%zu clipped=%d bos=%d\n",
            engine->prefix.size(), context_tokens, context_total, user_tokens,
            engine->prefix.size() + tokens.size(), context_clipped,
            engine->add_bos);
        const float* logits = nullptr;
        for (auto token : tokens) logits = model.forward(token, model.cached_tokens());
        engine->generated.clear();
        std::size_t used = 0;
        bool at_start = true;
        const std::size_t limit = std::min<std::size_t>(cfg.max_tokens, max_seq - model.cached_tokens());
        bool truncated = false;
        const char* stop_reason = cfg.max_tokens <= max_seq - model.cached_tokens() ? "max_tokens" : "sequence_limit";
        for (std::size_t step = 0; step < limit; ++step) {
            const auto sampled = sample(*engine, logits, cfg);
            if (!sampled) {
                if (engine->debug) std::fprintf(stderr, "[khoai] stop=invalid_logits step=%zu\n", step);
                throw std::runtime_error("invalid sampling logits");
            }
            const uint32_t next = *sampled;
            if (engine->debug) std::fprintf(stderr, "[khoai] token step=%zu id=%u\n", step, next);
            if (next == engine->tokenizer.eos_id()) { stop_reason = "eos"; break; }
            if (cfg.stop_token_count &&
                std::find(cfg.stop_tokens, cfg.stop_tokens + cfg.stop_token_count, next) !=
                    cfg.stop_tokens + cfg.stop_token_count) { stop_reason = "stop_id"; break; }
            if (!append_piece(output, output_capacity, used, at_start,
                              engine->tokenizer.token_piece(next))) {
                truncated = true;
                stop_reason = "output_capacity";
                break;
            }
            // The optional guard removes a duplicate command line before it reaches the caller.
            if (engine->stop_repeat_lines) {
                if (const auto duplicate = repeated_command_start({output, used})) {
                    used = *duplicate;
                    output[used] = '\0';
                    stop_reason = "repeat_line";
                    break;
                }
            }
            engine->generated.push_back(next);
            if (step + 1 < limit) logits = model.forward(next, model.cached_tokens());
        }
        if (engine->debug) std::fprintf(stderr, "[khoai] stop=%s generated=%zu visible_bytes=%zu\n",
                                         stop_reason, engine->generated.size(), used);
        model.keep_prefix_kv_cache(engine->prefix.size());
        return truncated ? -1 : 0;
    } catch (const std::exception& exc) {
        KHOAI_REPORT_ERROR("std::exception", exc.what());
        engine->model->reset_kv_cache();
        engine->prefix_ready = false;
        return -1;
    } catch (...) {
        KHOAI_REPORT_ERROR("unknown", "query failed");
        engine->model->reset_kv_cache();
        engine->prefix_ready = false;
        return -1;
    }
}
void khoai_reset_session(khoai_engine* engine) {
    if (engine && engine->model) { engine->model->reset_kv_cache(); engine->prefix_ready = false; }
}
void khoai_engine_free(khoai_engine* engine) { delete engine; }
}
