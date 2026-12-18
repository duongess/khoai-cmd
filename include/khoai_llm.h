#ifndef KHOAI_LLM_H
#define KHOAI_LLM_H
#include <stddef.h>
#include <stdint.h>
#define KHOAI_LLM_VERSION "0.1.0"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct khoai_engine khoai_engine;
/* Returns a static string owned by the library. */
const char* khoai_version(void);
/* A NULL config uses: 128 tokens, temperature 0 (greedy), top_p .9,
   repeat_penalty 1.1, top_k 3, max_hops 2, min_score 16.0,
   max_context_nodes 1, with no stop IDs or edge type filter. */
typedef struct khoai_generation_config {
    uint32_t max_tokens;
    float temperature;
    float top_p;
    float repeat_penalty;
    const uint32_t* stop_tokens;
    size_t stop_token_count;
    uint32_t top_k;
    uint32_t max_hops;
    float min_score;
    uint32_t max_context_nodes;
    const char* const* allowed_edge_types;
    size_t allowed_edge_type_count;
} khoai_generation_config;

/* arena_bytes=0 selects a 420 MiB aligned arena. Return 0 on success, -1 on error. */
khoai_engine* khoai_engine_create(size_t arena_bytes);
int khoai_load_model(khoai_engine* engine, const char* model_path, const char* vocab_path);
int khoai_load_graph_rag(khoai_engine* engine, const char* graph_path);
int khoai_set_system_prompt(khoai_engine* engine, const char* prompt);
/* Writes a NUL-terminated response; -1 also signals an insufficient output buffer. */
int khoai_query(khoai_engine* engine, const char* query,
                const khoai_generation_config* config, char* output, size_t output_capacity);
void khoai_reset_session(khoai_engine* engine);
void khoai_engine_free(khoai_engine* engine);
#ifdef __cplusplus
}
#endif
#endif
