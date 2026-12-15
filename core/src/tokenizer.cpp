#include "tokenizer.hpp"
#include <cstdio>
#include <cstring>
#include <limits>

namespace khoai {

bool BPETokenizer::load(const std::string& vocab_bin_path) {
    std::FILE* f = std::fopen(vocab_bin_path.c_str(), "rb");
    if (!f) return false;

    uint32_t magic = 0;
    uint32_t count = 0;
    if (std::fread(&magic, sizeof(uint32_t), 1, f) != 1 ||
        std::fread(&count, sizeof(uint32_t), 1, f) != 1) {
        std::fclose(f);
        return false;
    }

    // "KVOC" = 0x4B564F43
    if (magic != 0x4B564F43 || count == 0 || count > 200000) {
        std::fclose(f);
        return false;
    }

    id_to_token_.clear();
    scores_.clear();
    token_to_id_.clear();

    id_to_token_.reserve(count);
    scores_.reserve(count);
    token_to_id_.reserve(count);

    for (uint32_t i = 0; i < count; ++i) {
        float score = 0.0f;
        uint16_t len = 0;
        if (std::fread(&score, sizeof(float), 1, f) != 1 ||
            std::fread(&len, sizeof(uint16_t), 1, f) != 1) {
            std::fclose(f);
            return false;
        }

        std::string tok(len, '\0');
        if (len > 0 && std::fread(tok.data(), 1, len, f) != len) {
            std::fclose(f);
            return false;
        }

        if (tok == "<|bos|>") bos_id_ = i;
        if (tok == "<|eos|>") eos_id_ = i;

        id_to_token_.push_back(tok);
        scores_.push_back(score);
        token_to_id_[tok] = i;
    }

    std::fclose(f);
    return true;
}

std::vector<uint32_t> BPETokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> tokens;
    if (add_bos) tokens.push_back(bos_id_);
    if (text.empty() || id_to_token_.empty()) return tokens;

    // Metaspace prepends a marker to each ordinary segment, including text
    // immediately following a special token.
    std::string processed;
    processed.reserve(text.size() * 3 + 3);
    bool segment_start = true;
    for (std::size_t i = 0; i < text.size();) {
        if (text[i] == '<' && i + 3 < text.size() && text[i + 1] == '|') {
            const auto end = text.find("|>", i + 2);
            if (end != std::string::npos) {
                const auto tag = text.substr(i, end - i + 2);
                if (token_to_id_.contains(tag)) {
                    processed += tag;
                    i = end + 2;
                    segment_start = true;
                    continue;
                }
            }
        }
        if (segment_start && text[i] != ' ') processed += "\xE2\x96\x81";
        segment_start = false;
        if (text[i] == ' ') processed += "\xE2\x96\x81";
        else processed.push_back(text[i]);
        ++i;
    }

    std::size_t pos = 0;
    while (pos < processed.size()) {
        // Giữ nguyên các thẻ điều khiển <|...|>
        if (processed[pos] == '<' && pos + 3 < processed.size() && processed[pos + 1] == '|') {
            std::size_t end_tag = processed.find("|>", pos + 2);
            if (end_tag != std::string::npos) {
                std::string tag = processed.substr(pos, end_tag - pos + 2);
                auto it = token_to_id_.find(tag);
                if (it != token_to_id_.end()) {
                    tokens.push_back(it->second);
                    pos = end_tag + 2;
                    continue;
                }
            }
        }

        std::size_t char_len = 1;
        unsigned char c = static_cast<unsigned char>(processed[pos]);
        if ((c & 0xE0) == 0xC0) char_len = 2;
        else if ((c & 0xF0) == 0xE0) char_len = 3;
        else if ((c & 0xF8) == 0xF0) char_len = 4;
        if (pos + char_len > processed.size()) char_len = processed.size() - pos;

        std::string ch = processed.substr(pos, char_len);
        auto it = token_to_id_.find(ch);
        tokens.push_back(it != token_to_id_.end() ? it->second : 3u); // 3 = <|unk|>
        pos += char_len;
    }

    // Ghép cặp BPE theo điểm ưu tiên
    while (tokens.size() >= 2) {
        float best_score = -std::numeric_limits<float>::infinity();
        uint32_t best_id = 0;
        std::size_t best_idx = tokens.size();

        const std::size_t start_idx = add_bos ? 1 : 0;
        for (std::size_t i = start_idx; i + 1 < tokens.size(); ++i) {
            if (id_to_token_[tokens[i]].starts_with("<|") ||
                id_to_token_[tokens[i + 1]].starts_with("<|")) continue;
            std::string merged = id_to_token_[tokens[i]] + id_to_token_[tokens[i + 1]];
            auto it = token_to_id_.find(merged);
            if (it != token_to_id_.end()) {
                float sc = scores_[it->second];
                if (sc > best_score) {
                    best_score = sc;
                    best_id = it->second;
                    best_idx = i;
                }
            }
        }

        if (best_idx == tokens.size()) break;
        tokens[best_idx] = best_id;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    return tokens;
}

std::string BPETokenizer::decode_token(uint32_t token_id) const {
    if (token_id >= id_to_token_.size()) return "";
    const std::string& tok = id_to_token_[token_id];

    // Hide framing tokens from text output.
    if (tok == "<|bos|>" || tok == "<|eos|>" || tok == "<|pad|>") {
        return "";
    }

    // Thay ký tự '▁' (\xE2\x96\x81) ngược lại thành dấu cách ' '
    std::string out;
    out.reserve(tok.size());
    for (std::size_t i = 0; i < tok.size(); ++i) {
        if (i + 2 < tok.size() &&
            static_cast<unsigned char>(tok[i]) == 0xE2 &&
            static_cast<unsigned char>(tok[i + 1]) == 0x96 &&
            static_cast<unsigned char>(tok[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 2;
        } else {
            out.push_back(tok[i]);
        }
    }
    return out;
}

std::string_view BPETokenizer::token_piece(uint32_t token_id) const noexcept {
    if (token_id >= id_to_token_.size()) return {};
    return id_to_token_[token_id];
}

} // namespace khoai
