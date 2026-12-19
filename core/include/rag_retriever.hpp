#pragma once
#include <cstddef>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace khoai {

#pragma pack(push, 1)
struct GraphHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t node_count;
    uint32_t edge_count;
    uint64_t nodes_offset;
    uint64_t csr_offset;
    uint64_t edges_offset;
    uint64_t strings_offset;
    uint64_t strings_size;
};
struct GraphNode {
    uint32_t id;
    uint32_t label;
    uint32_t content;
    uint32_t type;
};
struct GraphNodeV2 {
    uint32_t id, label, content, type, aliases, tags;
};
struct GraphNodeV3 {
    uint32_t id, label, content, type, aliases, tags;
    uint32_t tool, summary, command_template, slots, seeds;
};
struct GraphEdge {
    uint32_t target;
    uint32_t type;
    float weight;
};
#pragma pack(pop)
static_assert(sizeof(GraphHeader) == 56);
static_assert(sizeof(GraphNode) == 16);
static_assert(sizeof(GraphNodeV2) == 24);
static_assert(sizeof(GraphNodeV3) == 44);
static_assert(sizeof(GraphEdge) == 12);

struct RetrievalConfig {
    std::size_t top_k = 3;
    std::size_t max_hops = 2;
    std::size_t max_nodes = 12;
    float min_score = 0.5f;
    double w_domain = 0.0;
    double w_intent = 3.0;
    double abs_floor = 2.0;
    double ratio = 0.2;
    double w_tool = 2.0;
    double w_text = 4.0;
    double w_seed = 4.0;
    double seed_cap = 0.5;
    double other_tool_factor = 0.3;
    bool soft = true;
    std::vector<std::string> allowed_edge_types;
};

struct RetrievedNode {
    std::string id;
    std::string label;
    double score;
    std::string command_template;
};

struct CandidateDiagnostic {
    std::string id;
    double score;
    std::string reason;
    bool domain_match = false;
    bool intent_match = false;
    double bm25 = 0;
    bool tool_mention = false;
    std::string command_template;
    std::string slots = "[]";
    std::string summary;
};

struct RetrievalDiagnostics {
    float min_score;
    double top_score;
    std::vector<std::string> folded_query_tokens;
    std::vector<std::string> mentioned_tools;
    std::vector<CandidateDiagnostic> candidates;
    double threshold = 0;
};

enum class SeedIndexMode { none, concat, per_seed };
struct SeedDocument {
    std::string node_id;
    std::string text;
};

class RagRetriever {
public:
    RagRetriever() = default;
    ~RagRetriever();
    RagRetriever(const RagRetriever&) = delete;
    RagRetriever& operator=(const RagRetriever&) = delete;
    bool load_graph(const std::string& path);
    std::string retrieve_context(const std::string& query, const RetrievalConfig& config = {},
                                 std::vector<RetrievedNode>* selected = nullptr,
                                 bool require_intent_match = false) const;
    RetrievalDiagnostics diagnose_retrieval(const std::string& query, float min_score,
                                            bool domain_filter = true,
                                            bool intent_filter = true) const;
    RetrievalDiagnostics diagnose_soft(const std::string& query, const RetrievalConfig& config) const;
    void set_index_metadata(bool enabled);
    bool set_seed_documents(const std::vector<SeedDocument>& seeds, SeedIndexMode mode,
                            double weight = 1.0);
    std::size_t node_count() const noexcept { return header_ ? header_->node_count : 0; }
    uint32_t graph_version() const noexcept { return header_ ? header_->version : 0; }

private:
    struct Posting { uint32_t document; uint32_t frequency; };
    static std::string normalize_vi_ascii(std::string_view input);
    static std::vector<std::string> tokenize_normalized(const std::string& text);
    std::string_view graph_string(uint32_t offset) const noexcept;
    GraphNode node(uint32_t index) const noexcept;
    void close_graph() noexcept;
    void* mapping_ = nullptr;
    std::size_t mapping_size_ = 0;
    const GraphHeader* header_ = nullptr;
    const GraphNode* nodes_ = nullptr;
    const GraphNodeV2* nodes_v2_ = nullptr;
    const GraphNodeV3* nodes_v3_ = nullptr;
    const uint64_t* csr_ = nullptr;
    const GraphEdge* edges_ = nullptr;
    std::vector<uint32_t> doc_lengths_;
    std::unordered_map<std::string, std::vector<Posting>> postings_;
    double avg_length_ = 0;
    std::vector<std::pair<uint32_t, std::string>> seed_documents_;
    std::vector<uint32_t> seed_lengths_;
    std::unordered_map<std::string, std::vector<Posting>> seed_postings_;
    double seed_avg_length_ = 0;
    double seed_weight_ = 1.0;
    SeedIndexMode seed_mode_ = SeedIndexMode::none;
    bool index_metadata_ = true;
    struct FieldIndex {
        std::vector<uint32_t> lengths;
        std::unordered_map<std::string, std::vector<Posting>> postings;
        double average_length = 0;
        std::size_t documents = 0;
    };
    std::array<FieldIndex, 3> fields_;
    std::vector<std::string> tool_names_;
    std::vector<std::pair<std::string, std::string>> synonyms_;
    void build_index();
};
} // namespace khoai
