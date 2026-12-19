#include "rag_retriever.hpp"
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstring>
#include <fcntl.h>
#include <queue>
#include <regex>
#include <sstream>
#include <unordered_set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace khoai {
namespace {
constexpr uint32_t graph_magic = 0x5052474bu; // KGRP, little endian
bool in_bounds(uint64_t offset, uint64_t bytes, uint64_t size) {
    return offset <= size && bytes <= size - offset;
}
char fold_vietnamese_codepoint(uint32_t cp) noexcept {
    if (cp < 0x80) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(cp)));
    }
    // Nhóm a: à á ạ ả ã â ầ ấ ậ ẩ ẫ ă ằ ắ ặ ẳ ẵ (và chữ hoa)
    if ((cp >= 0x00C0 && cp <= 0x00C5) || (cp >= 0x00E0 && cp <= 0x00E5) ||
        (cp >= 0x0102 && cp <= 0x0103) || (cp >= 0x1EA0 && cp <= 0x1EB7)) {
        return 'a';
    }
    // Nhóm d: đ Đ
    if (cp == 0x0110 || cp == 0x0111) {
        return 'd';
    }
    // Nhóm e: è é ẹ ẻ ẽ ê ề ế ệ ể ễ
    if ((cp >= 0x00C8 && cp <= 0x00CB) || (cp >= 0x00E8 && cp <= 0x00EB) ||
        (cp >= 0x1EB8 && cp <= 0x1EC7)) {
        return 'e';
    }
    // Nhóm i: ì í ị ỉ ĩ
    if ((cp >= 0x00CC && cp <= 0x00CF) || (cp >= 0x00EC && cp <= 0x00EF) ||
        (cp >= 0x0128 && cp <= 0x0129) || (cp >= 0x1EC8 && cp <= 0x1ECB)) {
        return 'i';
    }
    // Nhóm o: ò ó ọ ỏ õ ô ồ ố ộ ổ ỗ ơ ờ ớ ợ ở ỡ
    if ((cp >= 0x00D2 && cp <= 0x00D6) || (cp >= 0x00F2 && cp <= 0x00F6) ||
        (cp >= 0x01A0 && cp <= 0x01A1) || (cp >= 0x1ECC && cp <= 0x1EE3)) {
        return 'o';
    }
    // Nhóm u: ù ú ụ ủ ũ ư ừ ứ ự ử ữ
    if ((cp >= 0x00D9 && cp <= 0x00DC) || (cp >= 0x00F9 && cp <= 0x00FC) ||
        (cp >= 0x0168 && cp <= 0x0169) || (cp >= 0x01AF && cp <= 0x01B0) ||
        (cp >= 0x1EE4 && cp <= 0x1EF1)) {
        return 'u';
    }
    // Nhóm y: ỳ ý ỵ ỷ ỹ
    if (cp == 0x00DD || cp == 0x00FD || (cp >= 0x0178 && cp <= 0x0179) ||
        (cp >= 0x1EF2 && cp <= 0x1EF9)) {
        return 'y';
    }
    return ' ';
}

} // namespace
std::string RagRetriever::normalize_vi_ascii(std::string_view input) {
    std::string out;
    out.reserve(input.size());

    std::size_t i = 0;
    while (i < input.size()) {
        uint32_t cp = 0;
        std::size_t len = 1;
        unsigned char c = static_cast<unsigned char>(input[i]);

        if ((c & 0x80) == 0) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < input.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(input[i + 1]) & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < input.size()) {
            cp = ((c & 0x0F) << 12) |
                 ((static_cast<unsigned char>(input[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(input[i + 2]) & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < input.size()) {
            cp = ((c & 0x07) << 18) |
                 ((static_cast<unsigned char>(input[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(input[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(input[i + 3]) & 0x3F);
            len = 4;
        }

        if (cp >= 0x0300 && cp <= 0x036f) { i += len; continue; }
        char folded = fold_vietnamese_codepoint(cp);
        if (std::isalnum(static_cast<unsigned char>(folded))) {
            out.push_back(folded);
        } else {
            out.push_back(' ');
        }
        i += len;
    }
    return out;
}

std::vector<std::string> RagRetriever::tokenize_normalized(const std::string& text) {
    std::vector<std::string> tokens;
    std::istringstream input(text);
    std::string word;
    while (input >> word) if (word.size() >= 2) tokens.push_back(word);
    return tokens;
}
RagRetriever::~RagRetriever() { close_graph(); }
void RagRetriever::close_graph() noexcept {
    if (mapping_) munmap(mapping_, mapping_size_);
    mapping_ = nullptr;
    mapping_size_ = 0;
    header_ = nullptr;
    nodes_ = nullptr;
    nodes_v2_ = nullptr;
    nodes_v3_ = nullptr;
    csr_ = nullptr;
    edges_ = nullptr;
    doc_lengths_.clear();
    postings_.clear();
    seed_documents_.clear();
    seed_lengths_.clear();
    seed_postings_.clear();
    seed_mode_ = SeedIndexMode::none;
    seed_avg_length_ = 0;
    avg_length_ = 0;
    for (auto& field : fields_) field = {};
    tool_names_.clear();
    synonyms_.clear();
}
std::string_view RagRetriever::graph_string(uint32_t offset) const noexcept {
    if (!header_ || offset >= header_->strings_size) return {};
    const char* start = static_cast<const char*>(mapping_) + header_->strings_offset + offset;
    const void* end = std::memchr(start, 0, header_->strings_size - offset);
    if (!end) return {};
    return {start, static_cast<std::size_t>(static_cast<const char*>(end) - start)};
}
GraphNode RagRetriever::node(uint32_t index) const noexcept {
    if (nodes_v3_) {
        const auto& n = nodes_v3_[index];
        return {n.id, n.label, n.content, n.type};
    }
    if (nodes_v2_) {
        const auto& n = nodes_v2_[index];
        return {n.id, n.label, n.content, n.type};
    }
    return nodes_[index];
}
bool RagRetriever::load_graph(const std::string& path) {
    close_graph();
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(GraphHeader))) {
        close(fd); return false;
    }
    mapping_size_ = static_cast<std::size_t>(st.st_size);
    mapping_ = mmap(nullptr, mapping_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping_ == MAP_FAILED) { mapping_ = nullptr; mapping_size_ = 0; return false; }
    header_ = static_cast<const GraphHeader*>(mapping_);
    const uint64_t size = mapping_size_;
    if (header_->magic != graph_magic || (header_->version != 1 && header_->version != 2 && header_->version != 3) ||
        !in_bounds(header_->nodes_offset, uint64_t(header_->node_count) *
                   (header_->version == 1 ? sizeof(GraphNode) :
                    header_->version == 2 ? sizeof(GraphNodeV2) : sizeof(GraphNodeV3)), size) ||
        !in_bounds(header_->csr_offset, (uint64_t(header_->node_count) + 1) * sizeof(uint64_t), size) ||
        !in_bounds(header_->edges_offset, uint64_t(header_->edge_count) * sizeof(GraphEdge), size) ||
        !in_bounds(header_->strings_offset, header_->strings_size, size)) {
        close_graph(); return false;
    }
    const auto* base = static_cast<const uint8_t*>(mapping_);
    if (header_->version == 1) nodes_ = reinterpret_cast<const GraphNode*>(base + header_->nodes_offset);
    else if (header_->version == 2) nodes_v2_ = reinterpret_cast<const GraphNodeV2*>(base + header_->nodes_offset);
    else nodes_v3_ = reinterpret_cast<const GraphNodeV3*>(base + header_->nodes_offset);
    csr_ = reinterpret_cast<const uint64_t*>(base + header_->csr_offset);
    edges_ = reinterpret_cast<const GraphEdge*>(base + header_->edges_offset);
    if (csr_[0] != 0 || csr_[header_->node_count] != header_->edge_count) {
        close_graph(); return false;
    }
    for (uint32_t i = 0; i < header_->node_count; ++i) {
        const auto n = node(i);
        if (csr_[i] > csr_[i + 1] || csr_[i + 1] > header_->edge_count ||
            graph_string(n.id).empty() || graph_string(n.label).empty() ||
            graph_string(n.content).empty() || graph_string(n.type).empty() ||
            (nodes_v2_ && (graph_string(nodes_v2_[i].aliases).empty() ||
                           graph_string(nodes_v2_[i].tags).empty())) ||
            (nodes_v3_ && (graph_string(nodes_v3_[i].aliases).empty() ||
                           graph_string(nodes_v3_[i].tags).empty() ||
                           graph_string(nodes_v3_[i].tool).empty() ||
                           graph_string(nodes_v3_[i].summary).empty() ||
                           graph_string(nodes_v3_[i].command_template).empty() ||
                           graph_string(nodes_v3_[i].slots).empty() ||
                           graph_string(nodes_v3_[i].seeds).empty()))) {
            close_graph(); return false;
        }
    }
    for (uint32_t i = 0; i < header_->edge_count; ++i) {
        if (edges_[i].target >= header_->node_count || graph_string(edges_[i].type).empty() ||
            !std::isfinite(edges_[i].weight) || edges_[i].weight < 0) {
            close_graph(); return false;
        }
    }
    if (nodes_v3_) {
        const auto lexicon = graph_string(0);
        if (lexicon.empty()) { close_graph(); return false; }
        std::istringstream lines{std::string(lexicon)};
        std::string line;
        while (std::getline(lines, line)) {
            if (line == "-") continue;
            const auto tab = line.find('\t');
            if (tab == std::string::npos) { close_graph(); return false; }
            const std::string canonical = line.substr(0, tab);
            std::size_t begin = tab + 1;
            while (begin <= line.size()) {
                const auto end = line.find('|', begin);
                const auto variant = line.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
                if (canonical.empty() || variant.empty()) { close_graph(); return false; }
                synonyms_.emplace_back(variant, canonical);
                if (end == std::string::npos) break;
                begin = end + 1;
            }
        }
        for (uint32_t i = 0; i < header_->node_count; ++i) {
            const auto& n = nodes_v3_[i];
            const std::string tool(graph_string(n.tool));
            if (std::find(tool_names_.begin(), tool_names_.end(), tool) == tool_names_.end())
                tool_names_.push_back(tool);
            const auto encoded = graph_string(n.seeds);
            if (encoded == "\x1f") continue;
            std::size_t begin = 0;
            while (begin < encoded.size()) {
                const auto end = encoded.find('\x1e', begin);
                const auto seed = encoded.substr(begin, end == std::string_view::npos ?
                                                 std::string_view::npos : end - begin);
                if (seed.empty()) { close_graph(); return false; }
                seed_documents_.emplace_back(i, std::string(seed));
                if (end == std::string_view::npos) break;
                begin = end + 1;
            }
        }
        seed_mode_ = SeedIndexMode::per_seed;
    }
    build_index();
    return true;
}
void RagRetriever::set_index_metadata(bool enabled) {
    if (index_metadata_ == enabled) return;
    index_metadata_ = enabled;
    if (header_) build_index();
}
bool RagRetriever::set_seed_documents(const std::vector<SeedDocument>& seeds,
                                      SeedIndexMode mode, double weight) {
    if (!header_ || !std::isfinite(weight) || weight < 0) return false;
    std::unordered_map<std::string, uint32_t> node_ids;
    for (uint32_t i = 0; i < header_->node_count; ++i)
        node_ids.emplace(graph_string(node(i).id), i);
    std::vector<std::pair<uint32_t, std::string>> documents;
    documents.reserve(seeds.size());
    static const std::regex placeholder(R"(\{[a-zA-Z_][a-zA-Z_0-9]*\})");
    for (const auto& seed : seeds) {
        const auto found = node_ids.find(seed.node_id);
        if (found == node_ids.end() || seed.text.empty()) return false;
        documents.emplace_back(found->second, std::regex_replace(seed.text, placeholder, " "));
    }
    seed_documents_ = std::move(documents);
    seed_mode_ = mode;
    seed_weight_ = weight;
    build_index();
    return true;
}
void RagRetriever::build_index() {
    postings_.clear();
    seed_postings_.clear();
    seed_lengths_.clear();
    seed_avg_length_ = 0;
    doc_lengths_.resize(header_->node_count);
    std::vector<std::string> concat_seeds(header_->node_count);
    if (seed_mode_ == SeedIndexMode::concat) {
        for (const auto& [node_index, seed] : seed_documents_) {
            concat_seeds[node_index] += ' ';
            concat_seeds[node_index] += seed;
        }
    }
    std::size_t total = 0;
    for (uint32_t i = 0; i < header_->node_count; ++i) {
        const auto n = node(i);
        std::string text(graph_string(n.label));
        text += ' ';
        text += graph_string(n.content);
        if (index_metadata_ && nodes_v2_) {
            text += ' ';
            text += graph_string(nodes_v2_[i].aliases);
            text += ' ';
            text += graph_string(nodes_v2_[i].tags);
        } else if (index_metadata_ && nodes_v3_) {
            text += ' ';
            text += graph_string(nodes_v3_[i].aliases);
            text += ' ';
            text += graph_string(nodes_v3_[i].tags);
        }
        if (seed_mode_ == SeedIndexMode::concat) text += concat_seeds[i];
        auto terms = tokenize_normalized(normalize_vi_ascii(text));
        doc_lengths_[i] = static_cast<uint32_t>(terms.size());
        total += terms.size();
        std::unordered_map<std::string, uint32_t> frequencies;
        for (const auto& term : terms) ++frequencies[term];
        for (const auto& [term, count] : frequencies) postings_[term].push_back({i, count});
    }
    avg_length_ = doc_lengths_.empty() ? 0 : double(total) / doc_lengths_.size();
    if (seed_mode_ == SeedIndexMode::per_seed) {
        seed_lengths_.reserve(seed_documents_.size());
        std::size_t seed_total = 0;
        for (uint32_t i = 0; i < seed_documents_.size(); ++i) {
            auto terms = tokenize_normalized(normalize_vi_ascii(seed_documents_[i].second));
            seed_lengths_.push_back(static_cast<uint32_t>(terms.size()));
            seed_total += terms.size();
            std::unordered_map<std::string, uint32_t> frequencies;
            for (const auto& term : terms) ++frequencies[term];
            for (const auto& [term, count] : frequencies)
                seed_postings_[term].push_back({i, count});
        }
        seed_avg_length_ = seed_lengths_.empty() ? 0 : double(seed_total) / seed_lengths_.size();
    }
    for (auto& field : fields_) field = {};
    auto add_field_document = [&](std::size_t channel, const std::string& text, uint32_t document) {
        auto& field = fields_[channel];
        auto terms = tokenize_normalized(normalize_vi_ascii(text));
        field.lengths.push_back(static_cast<uint32_t>(terms.size()));
        field.average_length += double(terms.size());
        std::unordered_map<std::string, uint32_t> frequency;
        for (const auto& term : terms) ++frequency[term];
        for (const auto& [term, count] : frequency) field.postings[term].push_back({document, count});
    };
    for (uint32_t i = 0; i < header_->node_count; ++i) {
        const auto n = node(i);
        std::string tool = nodes_v3_ ? std::string(graph_string(nodes_v3_[i].tool)) :
                           std::string(graph_string(n.id));
        std::string body(graph_string(n.label));
        body += ' ';
        body += nodes_v3_ ? graph_string(nodes_v3_[i].summary) : graph_string(n.content);
        add_field_document(0, tool, i);
        add_field_document(1, body, i);
    }
    if (seed_mode_ == SeedIndexMode::per_seed || seed_mode_ == SeedIndexMode::concat) {
        for (uint32_t i = 0; i < seed_documents_.size(); ++i)
            add_field_document(2, seed_documents_[i].second, i);
    }
    for (auto& field : fields_) {
        field.documents = field.lengths.size();
        if (field.documents) field.average_length /= double(field.documents);
    }
}

RetrievalDiagnostics RagRetriever::diagnose_retrieval(const std::string& query, float min_score,
                                                      bool domain_filter, bool intent_filter) const {
    RetrievalDiagnostics report{};
    report.min_score = min_score;
    report.folded_query_tokens = tokenize_normalized(normalize_vi_ascii(query));
    if (!header_ || doc_lengths_.empty()) return report;
    const auto& terms = report.folded_query_tokens;
    static const std::unordered_set<std::string> generic = {
        "git", "docker", "xem", "kiem", "tra", "cho", "toi", "minh", "cua", "trong",
        "dang", "cac", "va", "roi", "lai", "tren", "nay", "nao", "lam", "sao",
        "can", "muon", "bang", "voi", "the", "bi", "file", "tep", "thay", "doi",
        "container", "chay", "ban", "hien", "tai"
    };
    std::vector<std::string> intent_terms;
    for (const auto& term : terms)
        if (!generic.contains(term) && std::find(intent_terms.begin(), intent_terms.end(), term) == intent_terms.end())
            intent_terms.push_back(term);
    std::string domain;
    if (std::find(terms.begin(), terms.end(), "git") != terms.end()) domain = "git-";
    else if (std::find(terms.begin(), terms.end(), "docker") != terms.end()) domain = "docker-";
    else if (std::find(terms.begin(), terms.end(), "cargo") != terms.end()) domain = "rust-";
    else if (std::find(terms.begin(), terms.end(), "python") != terms.end()) domain = "python-";

    const double count = double(doc_lengths_.size());
    std::vector<double> relevance(doc_lengths_.size(), 0.0);
    for (const auto& term : terms) {
        const auto found = postings_.find(term);
        if (found == postings_.end()) continue;
        const double df = double(found->second.size());
        for (const auto& posting : found->second) {
            const double idf = std::log((count - df + 0.5) / (df + 0.5) + 1.0);
            const double length = avg_length_ > 0 ? double(doc_lengths_[posting.document]) / avg_length_ : 0;
            relevance[posting.document] += idf * (double(posting.frequency) * 2.5) /
                     (double(posting.frequency) + 1.5 * (0.25 + 0.75 * length));
        }
    }
    if (seed_mode_ == SeedIndexMode::per_seed && !seed_lengths_.empty()) {
        std::vector<double> seed_relevance(seed_lengths_.size(), 0.0);
        const double seed_count = double(seed_lengths_.size());
        for (const auto& term : terms) {
            const auto found = seed_postings_.find(term);
            if (found == seed_postings_.end()) continue;
            const double df = double(found->second.size());
            const double idf = std::log((seed_count - df + 0.5) / (df + 0.5) + 1.0);
            for (const auto& posting : found->second) {
                const double length = seed_avg_length_ > 0 ?
                    double(seed_lengths_[posting.document]) / seed_avg_length_ : 0;
                seed_relevance[posting.document] += idf * (double(posting.frequency) * 2.5) /
                    (double(posting.frequency) + 1.5 * (0.25 + 0.75 * length));
            }
        }
        for (uint32_t i = 0; i < seed_relevance.size(); ++i) {
            const auto node_index = seed_documents_[i].first;
            relevance[node_index] = std::max(relevance[node_index],
                                             seed_weight_ * seed_relevance[i]);
        }
    }
    std::vector<std::pair<double, uint32_t>> ranked;
    ranked.reserve(relevance.size());
    for (uint32_t i = 0; i < relevance.size(); ++i)
        ranked.emplace_back(relevance[i], i);
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    report.top_score = ranked.empty() ? 0.0 : ranked.front().first;
    report.candidates.reserve(ranked.size());
    for (const auto& [score, i] : ranked) {
        const auto n = node(i);
        const std::string id(graph_string(n.id));
        const bool domain_match = !domain.empty() && std::string_view(id).starts_with(domain);
        const auto label_terms = tokenize_normalized(normalize_vi_ascii(
            id + " " + std::string(graph_string(n.label))));
        std::size_t matched = 0;
        for (const auto& term : intent_terms)
            if (std::find(label_terms.begin(), label_terms.end(), term) != label_terms.end()) ++matched;
        const bool intent_match = !intent_terms.empty() && !std::string_view(id).starts_with("vague-") &&
            !std::string_view(id).starts_with("scaffold-") &&
            matched >= std::min<std::size_t>(2, intent_terms.size());
        std::string reason;
        if (!(score > 0) || score < min_score) reason = "below_min_score";
        else if (domain_filter && !domain.empty() && !domain_match)
            reason = "domain_filter";
        else if (intent_filter && (std::string_view(id).starts_with("vague-") ||
                 std::string_view(id).starts_with("scaffold-") || intent_terms.empty()))
            reason = "intent_filter";
        else if (!intent_filter) reason = "accepted";
        else reason = intent_match ? "accepted" : "intent_filter";
        CandidateDiagnostic candidate{};
        candidate.id = id;
        candidate.score = score;
        candidate.reason = std::move(reason);
        candidate.domain_match = domain_match;
        candidate.intent_match = intent_match;
        candidate.bm25 = score;
        if (nodes_v3_) {
            candidate.command_template = graph_string(nodes_v3_[i].command_template);
            candidate.slots = graph_string(nodes_v3_[i].slots);
            candidate.summary = graph_string(nodes_v3_[i].summary);
        }
        report.candidates.push_back(std::move(candidate));
    }
    return report;
}

RetrievalDiagnostics RagRetriever::diagnose_soft(const std::string& query,
                                                 const RetrievalConfig& config) const {
    auto report = diagnose_retrieval(query, 0, false, false);
    if (!header_ || header_->node_count == 0) return report;
    const auto normalized_phrase = [](std::string_view value) {
        std::istringstream source(normalize_vi_ascii(value));
        std::string word;
        std::string result;
        while (source >> word) {
            if (!result.empty()) result += ' ';
            result += word;
        }
        return result;
    };
    const std::string normalized = " " + normalized_phrase(query) + " ";
    const auto phrase_present = [&](const std::string& phrase) {
        return normalized.find(" " + normalized_phrase(phrase) + " ") != std::string::npos;
    };
    static const std::vector<std::pair<std::string, std::string>> tool_aliases = {
        {"k8s", "kubectl"}, {"kube", "kubectl"}, {"k8", "kubectl"},
        {"docker compose", "docker-compose"}, {"dc", "docker-compose"}
    };
    for (const auto& tool : tool_names_) {
        bool mentioned = phrase_present(tool);
        for (const auto& [alias, canonical] : tool_aliases)
            if (canonical == tool && phrase_present(alias)) mentioned = true;
        if (mentioned) report.mentioned_tools.push_back(tool);
    }
    std::vector<std::string> expanded = report.folded_query_tokens;
    for (const auto& [variant, canonical] : synonyms_) {
        if (normalized.find(" " + variant + " ") == std::string::npos) continue;
        auto added = tokenize_normalized(canonical);
        for (const auto& term : added)
            if (std::find(expanded.begin(), expanded.end(), term) == expanded.end())
                expanded.push_back(term);
    }
    static const std::unordered_set<std::string> action_terms = {
        "list", "show", "liet", "ke", "hien", "thi", "find", "search", "tim",
        "check", "inspect", "kiem", "tra", "xem", "change", "modify", "thay",
        "doi", "copy", "sao", "chep", "move", "chuyen", "delete", "remove",
        "xoa", "create", "tao", "install", "cai", "dat", "update", "upgrade",
        "download", "upload", "tai", "run", "execute", "chay", "thuc", "stop",
        "dung", "restart", "sort", "sap", "count", "dem", "test", "verify"
    };
    static const std::unordered_set<std::string> stop_terms = {
        "the", "and", "for", "with", "from", "this", "that", "cua", "cac", "trong",
        "cho", "toi", "minh", "mot", "nhung", "bang", "voi", "nay", "dang"
    };
    std::vector<bool> non_intent_match(header_->node_count, false);
    for (const auto& term : expanded) {
        if (action_terms.contains(term) || stop_terms.contains(term)) continue;
        for (std::size_t channel = 0; channel < fields_.size(); ++channel) {
            if ((channel == 0 && config.w_tool == 0) ||
                (channel == 1 && config.w_text == 0) ||
                (channel == 2 && (config.w_seed == 0 || config.seed_cap == 0 || seed_weight_ == 0)))
                continue;
            const auto found = fields_[channel].postings.find(term);
            if (found == fields_[channel].postings.end()) continue;
            for (const auto& posting : found->second) {
                const uint32_t i = channel == 2 ? seed_documents_[posting.document].first : posting.document;
                non_intent_match[i] = true;
            }
        }
    }
    std::array<std::vector<double>, 3> channel_scores;
    for (std::size_t channel = 0; channel < fields_.size(); ++channel) {
        const auto& field = fields_[channel];
        std::vector<double> document_scores(field.documents, 0.0);
        for (const auto& term : expanded) {
            const auto found = field.postings.find(term);
            if (found == field.postings.end()) continue;
            const double count = double(field.documents);
            const double df = double(found->second.size());
            const double idf = std::log((count - df + 0.5) / (df + 0.5) + 1.0);
            for (const auto& posting : found->second) {
                const double length = field.average_length > 0 ?
                    double(field.lengths[posting.document]) / field.average_length : 0.0;
                document_scores[posting.document] += idf * (double(posting.frequency) * 2.5) /
                    (double(posting.frequency) + 1.5 * (0.25 + 0.75 * length));
            }
        }
        auto& nodes = channel_scores[channel];
        nodes.assign(header_->node_count, 0.0);
        for (uint32_t i = 0; i < document_scores.size(); ++i) {
            const uint32_t node_index = channel == 2 ? seed_documents_[i].first : i;
            nodes[node_index] = std::max(nodes[node_index], document_scores[i]);
        }
        const double top = *std::max_element(nodes.begin(), nodes.end());
        if (top > 0) for (double& value : nodes) value /= top;
    }
    std::unordered_map<std::string, uint32_t> positions;
    for (uint32_t i = 0; i < header_->node_count; ++i)
        positions.emplace(graph_string(node(i).id), i);
    for (auto& candidate : report.candidates) {
        const uint32_t i = positions.at(candidate.id);
        candidate.bm25 = config.w_tool * channel_scores[0][i] +
                         config.w_text * channel_scores[1][i] +
                         std::min(config.seed_cap,
                                  config.w_seed * seed_weight_ * channel_scores[2][i]);
        const std::string tool = nodes_v3_ ? std::string(graph_string(nodes_v3_[i].tool)) : "";
        candidate.tool_mention = std::find(report.mentioned_tools.begin(), report.mentioned_tools.end(),
                                           tool) != report.mentioned_tools.end();
        if (nodes_v3_) {
            candidate.command_template = graph_string(nodes_v3_[i].command_template);
            candidate.slots = graph_string(nodes_v3_[i].slots);
            candidate.summary = graph_string(nodes_v3_[i].summary);
        }
        candidate.score = candidate.bm25 + config.w_domain * candidate.domain_match;
        if (candidate.intent_match && ((non_intent_match[i] && candidate.bm25 > 0) ||
                                       candidate.tool_mention))
            candidate.score += config.w_intent;
        if (!report.mentioned_tools.empty() && !candidate.tool_mention)
            candidate.score *= config.other_tool_factor;
    }
    std::sort(report.candidates.begin(), report.candidates.end(), [](const auto& a, const auto& b) {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    });
    report.top_score = report.candidates.empty() ? 0 : report.candidates.front().score;
    report.threshold = std::max(config.abs_floor, config.ratio * report.top_score);
    report.min_score = static_cast<float>(config.abs_floor);
    for (auto& candidate : report.candidates)
        candidate.reason = (candidate.score >= report.threshold ||
                            (!report.mentioned_tools.empty() && candidate.bm25 > 0)) ?
            "accepted" : "below_min_score";
    return report;
}

std::string RagRetriever::retrieve_context(const std::string& query, const RetrievalConfig& config,
                                           std::vector<RetrievedNode>* selected,
                                           bool require_intent_match) const {
    if (selected) selected->clear();
    if (!header_ || doc_lengths_.empty() || config.top_k == 0 || config.max_nodes == 0) return {};
    auto terms = tokenize_normalized(normalize_vi_ascii(query));
    if (terms.empty()) return {};
    static const std::unordered_set<std::string> generic = {
        "git", "docker", "xem", "kiem", "tra", "cho", "toi", "minh", "cua", "trong",
        "dang", "cac", "va", "roi", "lai", "tren", "nay", "nao", "lam", "sao",
        "can", "muon", "bang", "voi", "the", "bi", "file", "tep", "thay", "doi",
        "container", "chay", "ban", "hien", "tai"
    };
    std::vector<std::string> intent_terms;
    for (const auto& term : terms)
        if (!generic.contains(term) && std::find(intent_terms.begin(), intent_terms.end(), term) == intent_terms.end())
            intent_terms.push_back(term);
    if (!config.soft && require_intent_match && intent_terms.empty()) return {};
    std::string domain;
    if (std::find(terms.begin(), terms.end(), "git") != terms.end()) domain = "git-";
    else if (std::find(terms.begin(), terms.end(), "docker") != terms.end()) domain = "docker-";
    else if (std::find(terms.begin(), terms.end(), "cargo") != terms.end()) domain = "rust-";
    else if (std::find(terms.begin(), terms.end(), "python") != terms.end()) domain = "python-";
    const auto intent_match = [&](uint32_t i) {
        const auto n = node(i);
        const std::string_view id = graph_string(n.id);
        if (id.starts_with("vague-") || id.starts_with("scaffold-") ||
            (!domain.empty() && !id.starts_with(domain))) return false;
        const auto label_terms = tokenize_normalized(normalize_vi_ascii(
            std::string(id) + " " + std::string(graph_string(n.label))));
        std::size_t matched = 0;
        for (const auto& term : intent_terms)
            if (std::find(label_terms.begin(), label_terms.end(), term) != label_terms.end()) ++matched;
        return matched >= std::min<std::size_t>(2, intent_terms.size());
    };
    std::vector<std::pair<double, uint32_t>> scores;
    const double count = double(doc_lengths_.size());
    std::vector<double> relevance(doc_lengths_.size(), 0.0);
    for (const auto& term : terms) {
        const auto found = postings_.find(term);
        if (found == postings_.end()) continue;
        const double df = double(found->second.size());
        for (const auto& posting : found->second) {
            const double idf = std::log((count - df + 0.5) / (df + 0.5) + 1.0);
            const double length = avg_length_ > 0 ? double(doc_lengths_[posting.document]) / avg_length_ : 0;
            relevance[posting.document] += idf * (double(posting.frequency) * 2.5) /
                     (double(posting.frequency) + 1.5 * (0.25 + 0.75 * length));
        }
    }
    std::vector<bool> eligible(relevance.size(), false);
    for (uint32_t i = 0; i < relevance.size(); ++i) {
        eligible[i] = relevance[i] >= config.min_score && relevance[i] > 0 &&
                      (!require_intent_match || intent_match(i));
        if (eligible[i]) scores.emplace_back(relevance[i], i);
    }
    std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    if (config.soft) {
        const auto report = diagnose_soft(query, config);
        scores.clear();
        std::fill(eligible.begin(), eligible.end(), false);
        std::unordered_map<std::string_view, uint32_t> positions;
        positions.reserve(header_->node_count);
        for (uint32_t i = 0; i < header_->node_count; ++i)
            positions.emplace(graph_string(node(i).id), i);
        for (const auto& candidate : report.candidates) {
            if (candidate.reason != "accepted") continue;
            const auto found = positions.find(candidate.id);
            if (found == positions.end()) continue;
            const auto i = found->second;
            eligible[i] = true;
            relevance[i] = candidate.score;
            scores.emplace_back(candidate.score, i);
        }
    }
    const std::size_t seeds = std::min(config.top_k, scores.size());
    const std::size_t frontier_limit = std::min<std::size_t>(
        65536, std::max<std::size_t>(config.max_nodes, seeds) * 8);
    struct Step { uint32_t node; std::size_t depth; double strength; };
    auto cmp = [](const Step& a, const Step& b) { return a.strength < b.strength; };
    std::priority_queue<Step, std::vector<Step>, decltype(cmp)> frontier(cmp);
    for (std::size_t i = 0; i < seeds; ++i) frontier.push({scores[i].second, 0, scores[i].first});
    std::vector<bool> seen(doc_lengths_.size(), false);
    std::string result;
    std::size_t emitted = 0;
    while (!frontier.empty() && emitted < config.max_nodes) {
        const auto step = frontier.top(); frontier.pop();
        if (require_intent_match && !eligible[step.node]) continue;
        if (seen[step.node]) continue;
        seen[step.node] = true;
        const auto node = this->node(step.node);
        if (!result.empty()) result += '\n';
        result += "Nút đồ thị: ";
        result += graph_string(node.id);
        result += "; mô tả và lệnh: ";
        result += graph_string(node.content);
        if (selected) {
            const std::string command_template = nodes_v3_ ?
                std::string(graph_string(nodes_v3_[step.node].command_template)) : "";
            selected->push_back({std::string(graph_string(node.id)),
                                 std::string(graph_string(node.label)), relevance[step.node],
                                 command_template});
        }
        ++emitted;
        if (step.depth >= config.max_hops) continue;
        for (uint64_t e = csr_[step.node]; e < csr_[step.node + 1]; ++e) {
            const auto& edge = edges_[e];
            const auto type = graph_string(edge.type);
            if (!config.allowed_edge_types.empty() &&
                std::find(config.allowed_edge_types.begin(), config.allowed_edge_types.end(), type) == config.allowed_edge_types.end()) continue;
            if (!seen[edge.target] && frontier.size() < frontier_limit) {
                frontier.push({edge.target, step.depth + 1, step.strength * double(edge.weight)});
            }
        }
    }
    return result;
}
} // namespace khoai
