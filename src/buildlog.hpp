#pragma once

#include "diagnostic.hpp"
#include "voice.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace csy {

class BuildLog {
public:
    static BuildLog& instance() {
        static BuildLog log;
        return log;
    }

    bool open(const std::string& path, std::string& why) {
        if (path.empty()) { why = "the log file name is empty"; return false; }
        const auto extension = std::filesystem::path(path).extension();
        if (extension == ".csy" || extension == ".csp" || extension == ".cso") {
            why = "'" + path + "' is reserved for source, project, or object files";
            return false;
        }
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0666);
        if (fd < 0) { why = "cannot write '" + path + "'"; return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) {
            ::close(fd);
            why = "'" + path + "' must be a regular file with one link";
            return false;
        }
        if (::ftruncate(fd, 0) == 0) file_ = ::fdopen(fd, "w");
        if (!file_) { ::close(fd); why = "cannot write '" + path + "'"; return false; }
        path_ = path;
        start_ = std::chrono::steady_clock::now();
        if (!registered_) {
            registered_ = true;
            std::atexit([]() { BuildLog::instance().finish(); });
        }
        return true;
    }

    bool active() const { return file_ != nullptr; }

    void line(const std::string& text) {
        if (!active()) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
        char stamp[32];
        std::snprintf(stamp, sizeof(stamp), "[%9.1f ms] ", ms);
        std::fputs(stamp, file_);
        std::fwrite(text.data(), 1, text.size(), file_);
        std::fputc('\n', file_);
        std::fflush(file_);
    }

    void note_diagnostics(const DiagBag& bag) {
        if (!active()) return;
        for (const auto& d : bag.items()) {
            const bool is_error = d.kind == Diagnostic::Error;
            if (is_error) saw_error_ = true;
            std::string where = d.file;
            if (d.line > 0) where += ":" + std::to_string(d.line) + ":" + std::to_string(d.col);
            const VoicedMessage voiced = voice_message(d.message);
            line(std::string(is_error ? "error   " : "warning ") + where + "  " + voiced.text);
            if (!voiced.fix.empty()) line("        fix: " + voiced.fix);
            for (const auto& step : d.trail) line("        " + step);
        }
        if (bag.suppressed_count() > 0) line(std::to_string(bag.suppressed_count()) + " more diagnostic(s) were not printed");
        if (bag.has_errors()) saw_error_ = true;
    }

    void mark_failed() { saw_error_ = true; }
    const std::string& path() const { return path_; }
    void mark_path_reported() { path_reported_ = true; }

private:
    void finish() {
        if (!active()) return;
        line(saw_error_ ? "finished with errors" : "finished");
        std::fclose(file_);
        file_ = nullptr;
        if (saw_error_ && !path_reported_) std::cerr << "  the full build log is in " << path_ << "\n";
    }

    std::FILE* file_ = nullptr;
    std::string path_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    bool saw_error_ = false;
    bool registered_ = false;
    bool path_reported_ = false;
};

}
