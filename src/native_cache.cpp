#include "native_cache.hpp"
#include "hash128.hpp"
#include "resource.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <iostream>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace csy::native_cache {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void dbg(const std::string& message) {
    if (std::getenv("CSY_JIT_DEBUG")) std::fprintf(stderr, "[csy][jit-debug] %s\n", message.c_str());
}

bool path_exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

std::string cache_dir() {
    const char* override_dir = std::getenv("CSY_JIT_CACHE_DIR");
    const std::string dir = (override_dir && *override_dir) ? std::string(override_dir)
                                                            : "/tmp/csy_native_jit-" + std::to_string(::geteuid());
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return {};
    struct stat st{};
    if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid()) return {};
    if ((st.st_mode & 0077) != 0 && ::chmod(dir.c_str(), 0700) != 0) return {};
    return dir;
}

bool read_owned_file(const std::string& path, std::string& out, size_t limit = 256u * 1024u * 1024u) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    bool ok = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == ::geteuid() && (st.st_mode & 0022) == 0 &&
              st.st_size >= 0 && static_cast<uint64_t>(st.st_size) <= limit;
    out.clear();
    if (ok) {
        char buffer[65536];
        for (;;) {
            const ssize_t count = ::read(fd, buffer, sizeof buffer);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) { ok = false; break; }
            if (count == 0) break;
            if (static_cast<size_t>(count) > limit - out.size()) { ok = false; break; }
            out.append(buffer, static_cast<size_t>(count));
        }
    }
    ::close(fd);
    return ok;
}

std::string jit_secret() {
    static std::string secret;
    static bool resolved = false;
    if (resolved) return secret;
    resolved = true;
    const char* configured = std::getenv("XDG_CONFIG_HOME");
    const char* home = std::getenv("HOME");
    std::string base;
    if (configured && configured[0] == '/') base = configured;
    else if (home && home[0] == '/') base = std::string(home) + "/.config";
    else return secret;
    ::mkdir(base.c_str(), 0755);
    const std::string dir = base + "/csyc";
    ::mkdir(dir.c_str(), 0700);
    const std::string path = dir + "/jit.key";
    std::string stored;
    if (read_owned_file(path, stored) && stored.size() == 64) {
        secret = stored;
        return secret;
    }
    unsigned char raw[32];
    const int rnd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (rnd < 0) return secret;
    size_t have = 0;
    while (have < sizeof raw) {
        const ssize_t count = ::read(rnd, raw + have, sizeof raw - have);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        have += static_cast<size_t>(count);
    }
    ::close(rnd);
    if (have != sizeof raw) return secret;
    static const char digits[] = "0123456789abcdef";
    std::string hex;
    for (unsigned char byte : raw) { hex.push_back(digits[byte >> 4]); hex.push_back(digits[byte & 15]); }
    const std::string tmp = path + ".tmp" + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return secret;
    const bool wrote = ::write(fd, hex.data(), hex.size()) == static_cast<ssize_t>(hex.size()) && ::fsync(fd) == 0;
    ::close(fd);
    if (!wrote || ::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); return secret; }
    secret = hex;
    return secret;
}

std::string library_signature(const std::string& secret, const std::string& c_source, const std::string& so_bytes) {
    return sha256_hex(secret + "\n" + sha256_hex(c_source) + "\n" + sha256_hex(so_bytes));
}

void prune_cache(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return;
    struct Entry { std::string path; time_t mtime; };
    std::vector<Entry> entries;
    while (struct dirent* de = ::readdir(d)) {
        const std::string name = de->d_name;
        if (name == "." || name == ".." || name.rfind(".lock-", 0) == 0 ||
            name.find(".tmp") != std::string::npos) continue;
        const std::string path = dir + "/" + name;
        struct stat st{};
        if (::lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) entries.push_back({path, st.st_mtime});
    }
    ::closedir(d);
    const time_t now = ::time(nullptr);
    std::sort(entries.begin(), entries.end(), [](const Entry& x, const Entry& y) { return x.mtime > y.mtime; });
    for (size_t i = 0; i < entries.size(); i++) {
        if (now - entries[i].mtime > 14 * 24 * 3600 || i >= 300) ::unlink(entries[i].path.c_str());
    }
}

bool write_file_atomic(const std::string& path, const std::string& content) {
    const std::string tmp = path + ".tmp" + std::to_string(::getpid());
    res::register_temp_path(tmp);
    const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    bool ok = fd >= 0;
    if (ok) {
        size_t written = 0;
        while (written < content.size()) {
            const ssize_t count = ::write(fd, content.data() + written, content.size() - written);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) { ok = false; break; }
            written += static_cast<size_t>(count);
        }
        ok = ok && ::fsync(fd) == 0;
        ok = ::close(fd) == 0 && ok;
    }
    ok = ok && ::rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) ::unlink(tmp.c_str());
    res::unregister_temp_path(tmp);
    return ok;
}

bool split_command_words(const std::string& command, std::vector<std::string>& words) {
    std::string word;
    char quote = 0;
    bool escaping = false;
    bool active = false;
    for (char c : command) {
        if (escaping) { word += c; escaping = false; active = true; continue; }
        if (c == '\\' && quote != '\'') { escaping = true; active = true; continue; }
        if (quote) {
            if (c == quote) quote = 0;
            else word += c;
            active = true;
            continue;
        }
        if (c == '\'' || c == '"') { quote = c; active = true; continue; }
        if (c == ' ' || c == '\t' || c == '\n') {
            if (active) { words.push_back(std::move(word)); word.clear(); active = false; }
            continue;
        }
        word += c;
        active = true;
    }
    if (escaping || quote) return false;
    if (active) words.push_back(std::move(word));
    return !words.empty();
}

int run_compiler(const std::vector<std::string>& command, const std::string& error_path) {
    const pid_t child = ::fork();
    if (child < 0) return -1;
    if (child == 0) {
        ::prctl(PR_SET_PDEATHSIG, SIGTERM);
        const int err_fd = ::open(error_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (err_fd < 0 || ::dup2(err_fd, STDERR_FILENO) < 0) _exit(126);
        if (err_fd != STDERR_FILENO) ::close(err_fd);
        std::vector<char*> args;
        args.reserve(command.size() + 1);
        for (const auto& part : command) args.push_back(const_cast<char*>(part.c_str()));
        args.push_back(nullptr);
        ::execvp(args[0], args.data());
        _exit(127);
    }
    res::set_active_child(child);
    int status = 0;
    while (::waitpid(child, &status, 0) < 0) {
        if (errno == EINTR) continue;
        res::set_active_child(0);
        return -1;
    }
    res::set_active_child(0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

class CacheBuildLock {
public:
    explicit CacheBuildLock(const std::string& path)
        : fd_(::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600)) {}
    ~CacheBuildLock() { if (fd_ >= 0) ::close(fd_); }
    bool acquire() const {
        if (fd_ < 0) return false;
        int status;
        do { status = ::flock(fd_, LOCK_EX); } while (status < 0 && errno == EINTR);
        return status == 0;
    }
private:
    int fd_;
};

} // namespace

std::string build_library(const std::string& c_source, size_t variant_count,
                          BuildProfile& profile, std::string& why) {
    const std::string dir = cache_dir();
    if (dir.empty()) { why = "cannot create a private native JIT cache directory"; return {}; }
    const char* cc_env = std::getenv("CC");
    std::vector<std::string> cmd;
    if (!cc_env || !*cc_env) cmd.emplace_back("cc");
    else if (!split_command_words(cc_env, cmd)) { why = "CC has unmatched quoting"; return {}; }
    const std::vector<std::string> flags = {"-O3", "-shared", "-fPIC", "-fno-math-errno", "-ffp-contract=off"};
    std::string key_material = c_source + "\n";
    if (const char* salt = std::getenv("CSY_JIT_CACHE_SALT")) key_material += std::string("salt=") + salt + "\n";
    for (const auto& w : cmd) key_material += w + " ";
    for (const auto& f : flags) key_material += f + " ";
    {
        const std::string& prog = cmd.front();
        bool found = false;
        if (prog.find('/') != std::string::npos) found = ::access(prog.c_str(), X_OK) == 0;
        else if (const char* path = std::getenv("PATH")) {
            std::string p = path;
            size_t start = 0;
            while (start <= p.size() && !found) {
                size_t end = p.find(':', start);
                if (end == std::string::npos) end = p.size();
                const std::string candidate = (end > start ? p.substr(start, end - start) : std::string(".")) + "/" + prog;
                found = ::access(candidate.c_str(), X_OK) == 0;
                start = end + 1;
            }
        }
        if (!found) { why = "no C compiler ('" + prog + "') was found"; return {}; }
    }
    const std::string hash = hash128_hex(key_material);
    const std::string so_path = dir + "/" + hash + ".so";
    const std::string c_path = dir + "/" + hash + ".c";
    // The fixed number of lock files keeps contention local without a file per cached program.
    const CacheBuildLock lock(dir + "/.lock-" + hash.substr(0, 2));
    if (!lock.acquire()) { why = "cannot lock the native JIT cache"; return {}; }

    const std::string sig_path = dir + "/" + hash + ".sig";
    bool cache_valid = false;
    if (path_exists(so_path)) {
        const std::string secret = jit_secret();
        std::string cached_c, cached_so, cached_sig;
        if (!secret.empty() && read_owned_file(c_path, cached_c) && cached_c == c_source &&
            read_owned_file(so_path, cached_so) && read_owned_file(sig_path, cached_sig))
            cache_valid = cached_sig == library_signature(secret, c_source, cached_so);
        if (!cache_valid) {
            dbg("ignoring a cached native build that failed its integrity check: " + so_path);
            ::unlink(so_path.c_str());
        }
    }
    if (cache_valid) { profile.cache = "hit"; dbg("using cached native build: " + so_path); return so_path; }
    profile.cache = "miss";

    if (!write_file_atomic(c_path, c_source)) { why = "failed to write generated C source to " + c_path; return {}; }
    std::cerr << "[csy] compiling " << variant_count << " native variant(s) (first run, cached after)...\n";
    const std::string tmp_so = so_path + ".tmp" + std::to_string(::getpid());
    res::register_temp_path(tmp_so);
    std::vector<std::string> full = cmd;
    full.insert(full.end(), flags.begin(), flags.end());
    full.insert(full.end(), {"-o", tmp_so, c_path, "-lm"});
    const double cc_started = now_ms();
    const int rc = run_compiler(full, dir + "/" + hash + ".err");
    profile.cc_ms = now_ms() - cc_started;
    if (rc != 0 || ::rename(tmp_so.c_str(), so_path.c_str()) != 0) {
        ::unlink(tmp_so.c_str());
        res::unregister_temp_path(tmp_so);
        why = rc == 127 ? "no C compiler ('" + cmd.front() + "') was found"
                        : "native compile failed (rc=" + std::to_string(rc) + "), see " + dir + "/" + hash + ".err";
        return {};
    }
    res::unregister_temp_path(tmp_so);
    {
        const std::string secret = jit_secret();
        std::string built_so;
        if (!secret.empty() && read_owned_file(so_path, built_so))
            write_file_atomic(sig_path, library_signature(secret, c_source, built_so));
    }
    prune_cache(dir);
    return so_path;
}

std::string stage_embedded_library(const std::string& library) {
    const std::string dir = cache_dir();
    if (dir.empty()) return {};
    const std::string path = dir + "/obj-" + hash128_hex(library) + ".so";
    std::string cached;
    if (read_owned_file(path, cached, library.size()) && cached == library) return path;
    return write_file_atomic(path, library) ? path : std::string{};
}

bool read_library_for_embedding(const std::string& path, std::string& library) {
    constexpr std::size_t max_embedded_library = 64u * 1024u * 1024u;
    std::string bytes;
    if (!read_owned_file(path, bytes, max_embedded_library)) return false;
    library = std::move(bytes);
    return true;
}

} // namespace csy::native_cache
