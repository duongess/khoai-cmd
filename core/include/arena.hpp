#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace khoai {

// Bộ cấp phát bộ nhớ tĩnh căn chỉnh 64-byte (Zero-Malloc trong lúc suy luận)
class StaticArena {
public:
    explicit StaticArena(std::size_t capacity_bytes);
    ~StaticArena();

    // Cấm sao chép để tránh double-free con trỏ
    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;

    // Cấp phát mảng kiểu T căn chỉnh 64-byte, khởi tạo về 0
    template <typename T>
    T* alloc(std::size_t count) {
        if (count == 0) return nullptr;
        if (count > capacity_ / sizeof(T)) {
            throw std::runtime_error("StaticArena allocation exceeds capacity");
        }
        const std::size_t bytes = count * sizeof(T);
        const std::size_t aligned_offset = align_up(offset_, 64);

        if (aligned_offset > capacity_ || bytes > capacity_ - aligned_offset) {
            throw std::runtime_error(
                "StaticArena tran bo nho! Can: " + std::to_string(aligned_offset + bytes) +
                " bytes, Toi da: " + std::to_string(capacity_) + " bytes."
            );
        }

        void* ptr = base_ptr_ + aligned_offset;
        offset_ = aligned_offset + bytes;
        return static_cast<T*>(ptr);
    }

    // Đặt lại con trỏ về một mốc đánh dấu (dùng cho bộ đệm tạm từng token)
    std::size_t mark() const noexcept { return offset_; }
    void rewind(std::size_t saved_mark);

    std::size_t used_bytes() const noexcept { return offset_; }
    std::size_t capacity_bytes() const noexcept { return capacity_; }

private:
    static constexpr std::size_t align_up(std::size_t val, std::size_t align) noexcept {
        return (val + align - 1) & ~(align - 1);
    }

    uint8_t* base_ptr_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
};

} // namespace khoai
