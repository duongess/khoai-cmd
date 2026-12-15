#include "rag_retriever.hpp"
#include <string>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    khoai::RagRetriever graph;
    if (!graph.load_graph(argv[1]) || graph.node_count() != 3) return 1;
    khoai::RetrievalConfig cfg;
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
    return 0;
}
