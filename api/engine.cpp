#include "khoai_llm.h"
#include "arena.hpp"
#include "emend_reporter.hpp"
#include "model.hpp"
#include "rag_retriever.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

struct khoai_engine {
    explicit khoai_engine(std::size_t bytes) : arena(bytes) {}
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
};

namespace {
bool append_piece(char* output, std::size_t capacity, std::size_t& used, std::string_view piece) {
    if (piece.starts_with("<|") && piece.ends_with("|>")) return true;
    for (std::size_t i = 0; i < piece.size(); ++i) {
        const bool metaspace = i + 2 < piece.size() &&
            static_cast<unsigned char>(piece[i]) == 0xe2 &&
            static_cast<unsigned char>(piece[i + 1]) == 0x96 &&
            static_cast<unsigned char>(piece[i + 2]) == 0x81;
        if (used + 1 >= capacity) { output[used] = '\0'; return false; }
        output[used++] = metaspace ? ' ' : piece[i];
        if (metaspace) i += 2;
    }
    output[used] = '\0';
    return true;
}
uint32_t sample(khoai_engine& engine, const float* logits, const khoai_generation_config& cfg) {
    auto& values = engine.candidates;
    const std::size_t vocab = values.size();
    float maximum = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        float value = logits[i];
        if (cfg.repeat_penalty > 1 &&
            std::find(engine.generated.begin(), engine.generated.end(), uint32_t(i)) != engine.generated.end()) {
            value = value < 0 ? value * cfg.repeat_penalty : value / cfg.repeat_penalty;
        }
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
    if (!(sum > 0)) return 0;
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
        engine->prefix = engine->tokenizer.encode("", true);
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
        auto prefix = engine->tokenizer.encode(proposed.empty() ? "" : proposed + "\n", true);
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
    const khoai_generation_config defaults{128, 0.7f, 0.9f, 1.1f, nullptr, 0, 3, 2, 0.5f, 12, nullptr, 0};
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
        std::string user_prompt = "<|query|>";
        user_prompt += query;
        user_prompt += "<|response|>";
        auto user_tokens = engine->tokenizer.encode(user_prompt, false);
        if (engine->prefix.size() + user_tokens.size() >= max_seq || user_tokens.empty()) return -1;
        std::vector<uint32_t> tokens;
        if (engine->graph_loaded) {
            khoai::RetrievalConfig retrieval;
            retrieval.top_k = cfg.top_k;
            retrieval.max_hops = cfg.max_hops;
            retrieval.min_score = cfg.min_score;
            retrieval.max_nodes = cfg.max_context_nodes;
            for (std::size_t i = 0; i < cfg.allowed_edge_type_count; ++i) {
                if (!cfg.allowed_edge_types[i]) return -1;
                retrieval.allowed_edge_types.emplace_back(cfg.allowed_edge_types[i]);
            }
            const std::string context = engine->rag.retrieve_context(query, retrieval);
            if (!context.empty()) {
                tokens = engine->tokenizer.encode("<|context|>" + context, false);
                const std::size_t room = max_seq - engine->prefix.size() - user_tokens.size() - 1;
                if (tokens.size() > room) tokens.resize(room);
            }
        }
        tokens.insert(tokens.end(), user_tokens.begin(), user_tokens.end());
        const float* logits = nullptr;
        for (auto token : tokens) logits = model.forward(token, model.cached_tokens());
        engine->generated.clear();
        std::size_t used = 0;
        const std::size_t limit = std::min<std::size_t>(cfg.max_tokens, max_seq - model.cached_tokens());
        bool truncated = false;
        for (std::size_t step = 0; step < limit; ++step) {
            const uint32_t next = sample(*engine, logits, cfg);
            if (next == engine->tokenizer.eos_id()) break;
            if (cfg.stop_token_count &&
                std::find(cfg.stop_tokens, cfg.stop_tokens + cfg.stop_token_count, next) !=
                    cfg.stop_tokens + cfg.stop_token_count) break;
            if (!append_piece(output, output_capacity, used, engine->tokenizer.token_piece(next))) {
                truncated = true;
                break;
            }
            engine->generated.push_back(next);
            if (step + 1 < limit) logits = model.forward(next, model.cached_tokens());
        }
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
