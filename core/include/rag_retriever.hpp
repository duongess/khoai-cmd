#pragma once
#include <cstddef>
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
struct GraphEdge {
    uint32_t target;
    uint32_t type;
    float weight;
};
#pragma pack(pop)
static_assert(sizeof(GraphHeader) == 56);
static_assert(sizeof(GraphNode) == 16);
static_assert(sizeof(GraphEdge) == 12);

struct RetrievalConfig {
    std::size_t top_k = 3;
    std::size_t max_hops = 2;
    std::size_t max_nodes = 12;
    float min_score = 0.5f;
    std::vector<std::string> allowed_edge_types;
};

struct RetrievedNode {
    std::string id;
    std::string label;
    double score;
};

struct CandidateDiagnostic {
    std::string id;
    double score;
    std::string reason;
};

struct RetrievalDiagnostics {
    float min_score;
    double top_score;
    std::vector<std::string> folded_query_tokens;
    std::vector<CandidateDiagnostic> candidates;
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
    std::size_t node_count() const noexcept { return header_ ? header_->node_count : 0; }

private:
    struct Posting { uint32_t document; uint32_t frequency; };
    static std::string normalize_vi_ascii(std::string_view input);
    static std::vector<std::string> tokenize_normalized(const std::string& text);
    std::string_view graph_string(uint32_t offset) const noexcept;
    void close_graph() noexcept;
    void* mapping_ = nullptr;
    std::size_t mapping_size_ = 0;
    const GraphHeader* header_ = nullptr;
    const GraphNode* nodes_ = nullptr;
    const uint64_t* csr_ = nullptr;
    const GraphEdge* edges_ = nullptr;
    std::vector<uint32_t> doc_lengths_;
    std::unordered_map<std::string, std::vector<Posting>> postings_;
    double avg_length_ = 0;
};
} // namespace khoai
