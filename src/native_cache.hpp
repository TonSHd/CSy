#pragma once

#include <cstddef>
#include <string>

namespace csy::native_cache {

struct BuildProfile {
    double cc_ms = 0;
    const char* cache = "none";
};

std::string build_library(const std::string& c_source, std::size_t variant_count,
                          BuildProfile& profile, std::string& why);
std::string stage_embedded_library(const std::string& library);
bool read_library_for_embedding(const std::string& path, std::string& library);

} // namespace csy::native_cache
