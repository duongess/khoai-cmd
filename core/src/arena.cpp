#include "arena.hpp"
#include <cstdlib>
#include <cstring>

namespace khoai {

StaticArena::StaticArena(std::size_t capacity_bytes) {
    // Làm tròn tổng dung lượng lên bội số của 64 bytes theo yêu cầu std::aligned_alloc
    capacity_ = align_up(capacity_bytes, 64);
    void* raw = std::aligned_alloc(64, capacity_);
    if (!raw) {
        throw std::runtime_error("Khong the cap phat StaticArena (" + std::to_string(capacity_) + " bytes)");
    }
    base_ptr_ = static_cast<uint8_t*>(raw);
    std::memset(base_ptr_, 0, capacity_);
    offset_ = 0;
}

StaticArena::~StaticArena() {
    if (base_ptr_ != nullptr) {
        std::free(base_ptr_);
        base_ptr_ = nullptr;
    }
}

void StaticArena::rewind(std::size_t saved_mark) {
    if (saved_mark > offset_) {
        throw std::runtime_error("StaticArena rewind khong hop le: moc vuot qua offset hien tai.");
    }
    offset_ = saved_mark;
}

} // namespace khoai