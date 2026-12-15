#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace khoai {

class BPETokenizer {
public:
    BPETokenizer() = default;

    // Nạp file data/model/vocab.bin xuất từ Python
    bool load(const std::string& vocab_bin_path);

    // Mã hóa chuỗi văn bản sang danh sách Token ID
    std::vector<uint32_t> encode(const std::string& text, bool add_bos = true) const;

    // Giải mã 1 Token ID thành chuỗi ký tự UTF-8
    std::string decode_token(uint32_t token_id) const;
    std::string_view token_piece(uint32_t token_id) const noexcept;

    uint32_t bos_id() const noexcept { return bos_id_; }
    uint32_t eos_id() const noexcept { return eos_id_; }
    std::size_t vocab_size() const noexcept { return id_to_token_.size(); }

private:
    std::vector<std::string> id_to_token_;
    std::vector<float> scores_;
    std::unordered_map<std::string, uint32_t> token_to_id_;

    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
};

} // namespace khoai
