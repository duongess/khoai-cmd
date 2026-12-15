#include <khoai_llm.h>
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: app MODEL VOCAB GRAPH QUERY\n";
        return 2;
    }
    std::unique_ptr<khoai_engine, decltype(&khoai_engine_free)> engine(
        khoai_engine_create(0), khoai_engine_free);
    if (!engine || khoai_load_model(engine.get(), argv[1], argv[2]) != 0 ||
        khoai_load_graph_rag(engine.get(), argv[3]) != 0 ||
        khoai_set_system_prompt(engine.get(), "Answer briefly.") != 0) {
        std::cerr << "failed to initialize khoai " << khoai_version() << '\n';
        return 1;
    }
    char output[4096]{};
    if (khoai_query(engine.get(), argv[4], nullptr, output, sizeof(output)) != 0) {
        std::cerr << "query failed\n";
        return 1;
    }
    std::cout << output << '\n';
}
