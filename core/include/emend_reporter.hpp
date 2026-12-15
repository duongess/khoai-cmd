#pragma once

#include <string_view>

namespace khoai {

// Reporting is best effort and does nothing without Emend credentials or libcurl.
void report_error(std::string_view type, std::string_view message,
                  const char* file, int line, const char* function) noexcept;

}

#define KHOAI_REPORT_ERROR(type, message) \
    ::khoai::report_error(type, message, __FILE__, __LINE__, __func__)
