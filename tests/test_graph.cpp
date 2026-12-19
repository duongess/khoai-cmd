#include "rag_retriever.hpp"
#include <algorithm>
#include <cmath>
#include <string>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    khoai::RagRetriever graph;
    if (!graph.load_graph(argv[1]) || graph.node_count() != 3) return 1;
    khoai::RetrievalConfig cfg;
    cfg.soft = false;
    cfg.top_k = 1;
    cfg.max_hops = 1;
    cfg.max_nodes = 2;
    cfg.min_score = 0.1f;
    cfg.allowed_edge_types = {"next_step"};
    const std::string found = graph.retrieve_context("git status", cfg);
    if (found.find("git-status") == std::string::npos ||
        found.find("git-diff") == std::string::npos ||
        found.find("docker-ps") != std::string::npos) return 1;
    cfg.min_score = 1000.0f;
    if (!graph.retrieve_context("git status", cfg).empty()) return 1;
    cfg.min_score = 0.1f;
    cfg.max_hops = 0;
    if (graph.retrieve_context("git status", cfg).find("git-diff") != std::string::npos) return 1;
    const auto diagnosis = graph.diagnose_retrieval("git status", 0.1f);
    if (diagnosis.candidates.size() != 3 || diagnosis.folded_query_tokens.size() != 2 ||
        diagnosis.candidates.front().id != "git-status" ||
        diagnosis.candidates.front().reason != "accepted" || diagnosis.top_score <= 0) return 1;
    cfg.top_k = 1;
    cfg.max_nodes = 1;
    std::vector<khoai::RetrievedNode> selected;
    graph.retrieve_context("git status", cfg, &selected, true);
    if (selected.size() != 1 || selected.front().id != diagnosis.candidates.front().id ||
        std::abs(selected.front().score - diagnosis.candidates.front().score) > 1e-6 ||
        selected.front().command_template != "Inspect repository changes") return 1;
    const auto rejected = graph.diagnose_retrieval("git status", 1000.0f);
    if (rejected.candidates.front().reason != "below_min_score") return 1;
    const auto filtered = graph.diagnose_retrieval("git docker", 0.0f);
    const auto docker = std::find_if(filtered.candidates.begin(), filtered.candidates.end(),
                                     [](const auto& item) { return item.id == "docker-ps"; });
    const auto git = std::find_if(filtered.candidates.begin(), filtered.candidates.end(),
                                  [](const auto& item) { return item.id == "git-status"; });
    if (docker == filtered.candidates.end() || docker->reason != "domain_filter" ||
        git == filtered.candidates.end() || git->reason != "intent_filter") return 1;
    const auto no_intent = graph.diagnose_retrieval("git docker", 0.0f, true, false);
    const auto no_intent_git = std::find_if(no_intent.candidates.begin(), no_intent.candidates.end(),
                                            [](const auto& item) { return item.id == "git-status"; });
    if (no_intent_git == no_intent.candidates.end() || no_intent_git->reason != "accepted") return 1;
    const auto pure_bm25 = graph.diagnose_retrieval("git docker", 0.0f, false, false);
    const auto pure_docker = std::find_if(pure_bm25.candidates.begin(), pure_bm25.candidates.end(),
                                          [](const auto& item) { return item.id == "docker-ps"; });
    if (pure_docker == pure_bm25.candidates.end() || pure_docker->reason != "accepted" ||
        pure_docker->score != docker->score) return 1;
    cfg.soft = true;
    cfg.abs_floor = 0;
    cfg.ratio = 0.2;
    const auto soft = graph.diagnose_soft("git status", cfg);
    if (soft.candidates.front().id != "git-status" ||
        soft.candidates.front().score <= soft.candidates.front().bm25 ||
        soft.candidates.front().reason != "accepted") return 1;
    return 0;
}
