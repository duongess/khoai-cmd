#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
struct Fixture {
    std::string system;
    std::string context;
    std::string command_template;
    std::string query;
    std::string target;
    std::string expected;
};

Fixture load_fixture(const char* path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open fixture");
    const std::vector<std::string_view> names = {
        "system", "context", "template", "query", "target", "expected"
    };
    std::vector<std::string> values;
    for (const auto name : names) {
        std::string line;
        if (!std::getline(input, line)) throw std::runtime_error("fixture has too few lines");
        const std::string prefix = std::string(name) + "=";
        if (!line.starts_with(prefix)) throw std::runtime_error("fixture field order differs");
        values.push_back(line.substr(prefix.size()));
    }
    std::string extra;
    if (std::getline(input, extra)) throw std::runtime_error("fixture has too many lines");
    if (values[2].empty() || values[3].empty() || values[4].empty())
        throw std::runtime_error("template, query, and target must be nonempty");
    std::string expected;
    for (std::size_t i = 0; i < values[5].size(); ++i) {
        if (values[5][i] == '\\' && i + 1 < values[5].size() && values[5][i + 1] == 'n') {
            expected += '\n';
            ++i;
        } else {
            expected += values[5][i];
        }
    }
    return {values[0], values[1], values[2], values[3], values[4], expected};
}

std::string render(const Fixture& fixture) {
    std::string text;
    if (!fixture.system.empty()) text += fixture.system + "\n";
    if (!fixture.context.empty()) text += "<|context|>" + fixture.context;
    text += "<|template|>" + fixture.command_template;
    text += "<|query|>" + fixture.query;
    text += "<|response|>" + fixture.target + "<|eos|>";
    return text;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test_prompt_contract FIXTURE\n";
        return 2;
    }
    try {
        const Fixture fixture = load_fixture(argv[1]);
        const std::string actual = render(fixture);
        if (actual != fixture.expected) {
            std::cerr << argv[1] << ": C++ differs from golden bytes\n";
            return 1;
        }
        std::cout.write(actual.data(), static_cast<std::streamsize>(actual.size()));
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
