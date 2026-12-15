#pragma once

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <string>

namespace csy {

inline std::string user_data_directory() {
    const char* configured = std::getenv("XDG_DATA_HOME");
    if (configured && configured[0] == '/') return configured;
    const char* home = std::getenv("HOME");
    if (home && home[0] == '/') return std::string(home) + "/.local/share";
    return {};
}

inline std::string user_cuda_plugin_path() {
    const std::string base = user_data_directory();
    return base.empty() ? std::string() : base + "/csyc/lib/libcsy_ai_cuda.so";
}

inline std::string user_cuda_runtime_root() {
    const std::string base = user_data_directory();
    return base.empty() ? std::string() : base + "/csyc/cuda";
}

inline bool is_private_to_user(const std::string& path, bool directory) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) != 0) return false;
    if (directory ? !S_ISDIR(st.st_mode) : !S_ISREG(st.st_mode)) return false;
    return st.st_uid == ::geteuid() && (st.st_mode & 0022) == 0;
}

inline bool is_trusted_user_library(const std::string& path) {
    const std::size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return false;
    return is_private_to_user(path, false) && is_private_to_user(path.substr(0, slash), true);
}

}
