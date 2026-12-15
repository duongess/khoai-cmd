#include "emend_reporter.hpp"

#include <cstdlib>
#include <fstream>
#include <string>

#ifdef KHOAI_HAS_CURL
#include <curl/curl.h>
#endif

namespace khoai {
namespace {

#ifdef KHOAI_HAS_CURL
std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string setting(const char* name) {
    if (const char* value = std::getenv(name)) return value;
#ifdef KHOAI_SOURCE_ROOT
    std::ifstream file(std::string(KHOAI_SOURCE_ROOT) + "/.env");
#else
    std::ifstream file(".env");
#endif
    std::string line;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.starts_with("export ")) line = trim(line.substr(7));
        if (line.empty() || line[0] == '#') continue;
        const auto split = line.find('=');
        if (split == std::string::npos || trim(line.substr(0, split)) != name) continue;
        auto value = trim(line.substr(split + 1));
        if (value.size() >= 2 && (value[0] == '\'' || value[0] == '"') && value.back() == value[0]) {
            value = value.substr(1, value.size() - 2);
        }
        return value;
    }
    return {};
}

std::string escape_json(std::string_view value) {
    std::string result;
    result.reserve(value.size() + 8);
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char ch : value) {
        switch (ch) {
        case '"': result += "\\\""; break;
        case '\\': result += "\\\\"; break;
        case '\n': result += "\\n"; break;
        case '\r': result += "\\r"; break;
        case '\t': result += "\\t"; break;
        default:
            if (ch < 0x20) {
                result += "\\u00";
                result += hex[ch >> 4];
                result += hex[ch & 0xf];
            } else {
                result += static_cast<char>(ch);
            }
        }
    }
    return result;
}

std::string source_path(const char* file) {
    std::string path = file ? file : "";
#ifdef KHOAI_SOURCE_ROOT
    constexpr std::string_view root = KHOAI_SOURCE_ROOT;
    if (path.size() > root.size() && path.compare(0, root.size(), root) == 0 &&
        path[root.size()] == '/') {
        path.erase(0, root.size() + 1);
    }
#endif
    return path;
}

struct CurlRuntime {
    CurlRuntime() : ready(curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK) {}
    ~CurlRuntime() { if (ready) curl_global_cleanup(); }
    bool ready;
};

size_t discard_response(char* data, size_t size, size_t count, void*) {
    (void)data;
    return size * count;
}
#endif

}  // namespace

void report_error(std::string_view type, std::string_view message,
                  const char* file, int line, const char* function) noexcept {
#ifdef KHOAI_HAS_CURL
    try {
        const std::string url = setting("EMEND_INGEST_URL");
        const std::string key = setting("EMEND_INGEST_KEY");
        if (url.empty() || key.empty() || key == "<ingest key>") return;
        static CurlRuntime runtime;
        if (!runtime.ready) return;
        const std::string path = source_path(file);
        const std::string environment = setting("APP_ENV");
        const std::string release = setting("APP_RELEASE");
        const std::string body = "{\"exception\":{\"type\":\"" + escape_json(type) +
            "\",\"value\":\"" + escape_json(message.substr(0, 1000)) +
            "\"},\"stacktrace\":[{\"filename\":\"" + escape_json(path) +
            "\",\"lineno\":" + std::to_string(line) + ",\"function\":\"" +
            escape_json(function ? function : "") + "\",\"in_app\":true}]" +
            (!environment.empty() ? ",\"environment\":\"" + escape_json(environment) + "\"" : "") +
            (!release.empty() ? ",\"release\":\"" + escape_json(release.substr(0, 255)) + "\"" : "") + "}";
        CURL* curl = curl_easy_init();
        if (!curl) return;
        const std::string auth = "Authorization: Bearer " + key;
        curl_slist* headers = curl_slist_append(nullptr, "Content-Type: application/json");
        if (headers) {
            curl_slist* with_auth = curl_slist_append(headers, auth.c_str());
            if (with_auth) {
                headers = with_auth;
                curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
                curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
                curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
                curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
                curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, 1000L);
                curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, 5000L);
                curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
                curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, discard_response);
                curl_easy_perform(curl);
            }
            curl_slist_free_all(headers);
        }
        curl_easy_cleanup(curl);
    } catch (...) {
        // Reporting must never change the engine's result.
    }
#else
    (void)type;
    (void)message;
    (void)file;
    (void)line;
    (void)function;
#endif
}

}  // namespace khoai
