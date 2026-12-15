#pragma once

#include "buildlog.hpp"

#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

namespace csy {

class BuildUi {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr int kStages = 6;

    struct Header {
        std::string version;
        std::string os;
        unsigned threads = 0;
        std::string budget;
    };

    struct MemorySample {
        uint64_t now = 0;
        uint64_t peak = 0;
        uint64_t budget = 0;
    };

    struct Summary {
        std::string output;
        uint64_t output_bytes = 0;
        std::string native_text;
        bool run_mode = false;
    };

    BuildUi(bool verbose, bool force_plain, bool plain_lines)
        : verbose_(verbose), plain_lines_(plain_lines || verbose), begin_(Clock::now()), guard_(this) {
        live_ = !force_plain && detect_live();
        for (int i = 0; i < kStages; ++i) rows_[i].name = kNames[i];
    }

    BuildUi(const BuildUi&) = delete;
    BuildUi& operator=(const BuildUi&) = delete;

    ~BuildUi() {
        if (!finished_) close_failed();
        shutdown();
    }

    bool live() const { return live_; }

    std::string n(uint64_t value) const { return live_ ? grouped(value) : std::to_string(value); }

    static std::string size_label(uint64_t bytes) { return size_text(bytes); }

    static std::string plural(uint64_t count, const std::string& noun) {
        return std::to_string(count) + " " + noun + (count == 1 ? "" : "s");
    }

    void set_memory_probe(std::function<MemorySample()> probe) {
        std::lock_guard<std::mutex> lock(mutex_);
        probe_ = std::move(probe);
    }

    void banner(const Header& header) {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::string budget = header.budget;
        if (live_) {
            orig_ = std::cerr.rdbuf(&guard_);
            guard_.target = orig_;
            intercepting_ = true;
            std::string out;
            out += "\n  " + paint("1", "CSYC " + header.version) + "\n";
            out += "  " + paint("2", "Detected OS:") + " " + header.os + "\n";
            out += "  " + paint("2", "Threads:") + " " + std::to_string(header.threads) + "\n";
            out += "  " + paint("2", "Memory Budget:") + " " + budget + "\n\n";
            out += "  " + paint("1", "Building now...") + "\n\n";
            raw_write(out);
            at_line_start_ = true;
            ticker_ = std::thread([this] { tick_loop(); });
        } else if (plain_lines_ && verbose_) {
            std::cerr << "CSYC " << header.version << "\n"
                      << "Detected OS: " << header.os << "\n"
                      << "Threads: " << header.threads << "\n"
                      << "Memory Budget: " << budget << "\n";
        }
    }

    void start(int stage) {
        std::lock_guard<std::mutex> lock(mutex_);
        Row& row = rows_[stage - 1];
        row.state = State::Active;
        row.started = Clock::now();
        row.fraction = -1;
        row.live = "working";
        active_ = stage;
        if (live_) draw_locked();
    }

    void progress(int stage, double fraction, const std::string& text) {
        std::lock_guard<std::mutex> lock(mutex_);
        Row& row = rows_[stage - 1];
        row.fraction = std::max(0.0, std::min(1.0, fraction));
        row.live = text;
    }

    void set_parts(int stage, std::vector<std::string> parts) {
        std::lock_guard<std::mutex> lock(mutex_);
        rows_[stage - 1].parts = std::move(parts);
        if (live_ && rows_[stage - 1].state != State::Active) draw_locked();
    }

    void detail(int stage, const std::string& text) {
        if (!verbose_) return;
        std::lock_guard<std::mutex> lock(mutex_);
        rows_[stage - 1].details.push_back(text);
    }

    void set_backend(const std::string& name) {
        std::lock_guard<std::mutex> lock(mutex_);
        backend_ = name;
    }

    void done(int stage, std::vector<std::string> parts) {
        std::lock_guard<std::mutex> lock(mutex_);
        Row& row = rows_[stage - 1];
        if (row.state == State::Waiting) row.started = Clock::now();
        row.ms = elapsed_ms(row.started);
        row.state = State::Done;
        row.parts = std::move(parts);
        row.fraction = -1;
        if (active_ == stage) active_ = 0;
        BuildLog::instance().line("stage " + std::to_string(stage) + "/" + std::to_string(kStages) + ": " +
                                  row.name + ": " + join(row.parts, ", "));
        if (live_) draw_locked();
        else if (plain_lines_) {
            std::cerr << plain_row(stage) << "\n";
            for (size_t i = 0; i < row.details.size(); ++i)
                std::cerr << "        " << (i + 1 == row.details.size() ? "`-- " : "|-- ") << row.details[i] << "\n";
        }
    }

    void hold() {
        std::lock_guard<std::mutex> lock(mutex_);
        held_ = true;
        if (live_ && drawn_lines_ > 0) {
            raw_write("\r\x1b[" + std::to_string(drawn_lines_) + "A\x1b[J");
            drawn_lines_ = 0;
        }
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        held_ = false;
        if (live_) draw_locked();
    }

    void add_errors(size_t count) { errors_ += count; }
    void add_warnings(size_t count) { warnings_ += count; }
    size_t warnings() const { return warnings_; }

    void finish_ok(const Summary& summary) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (finished_) return;
            finished_ = true;
            const double total = elapsed_ms(begin_);
            const MemorySample mem = sample();
            if (live_) {
                final_ = true;
                draw_locked();
                raw_write(success_text(summary, total, mem));
            } else if (plain_lines_) {
                std::string line = "[build done] ok";
                if (!summary.output.empty()) line += "  " + summary.output + "  " + size_text(summary.output_bytes);
                line += "  " + ms_text(total);
                std::cerr << line << "\n";
            }
        }
        shutdown();
    }

    static void flush_pending() {
        std::string& tail = pending_tail();
        if (tail.empty()) return;
        std::cerr << tail;
        std::cerr.flush();
        tail.clear();
    }

private:
    enum class State { Waiting, Active, Done, Failed, Skipped };

    struct Row {
        const char* name = "";
        State state = State::Waiting;
        std::vector<std::string> parts;
        std::vector<std::string> details;
        double ms = 0;
        Clock::time_point started = Clock::now();
        double fraction = -1;
        std::string live;
    };

    struct GuardBuf : std::streambuf {
        explicit GuardBuf(BuildUi* owner) : ui(owner) {}
        BuildUi* ui;
        std::streambuf* target = nullptr;

    protected:
        int_type overflow(int_type ch) override {
            if (traits_type::eq_int_type(ch, traits_type::eof())) return traits_type::not_eof(ch);
            const char c = traits_type::to_char_type(ch);
            return ui->forward(&c, 1) == 1 ? ch : traits_type::eof();
        }
        std::streamsize xsputn(const char* s, std::streamsize count) override { return ui->forward(s, count); }
        int sync() override { return target ? target->pubsync() : 0; }
    };

    static constexpr const char* kNames[kStages] = {"read + parse", "syntax check", "resolve",
                                                      "bytecode",     "native",       "write output"};

    static std::string& pending_tail() {
        static std::string tail;
        return tail;
    }

    static bool detect_live() {
        if (!::isatty(STDERR_FILENO)) return false;
        const char* no_color = std::getenv("NO_COLOR");
        if (no_color && *no_color) return false;
        const char* ci = std::getenv("CI");
        if (ci && *ci) return false;
        const char* term = std::getenv("TERM");
        if (!term || !*term || std::string(term) == "dumb") return false;
        winsize ws{};
        if (::ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col != 0 && ws.ws_col < 60) return false;
        return true;
    }

    static double elapsed_ms(Clock::time_point since) {
        return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
    }

    static std::string grouped(uint64_t value) {
        std::string digits = std::to_string(value);
        std::string out;
        int count = 0;
        for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
            if (count > 0 && count % 3 == 0) out.insert(out.begin(), ',');
            out.insert(out.begin(), *it);
            ++count;
        }
        return out;
    }

    static std::string ms_text(double ms) {
        char buf[32];
        if (ms < 0.5) return "<1 ms";
        if (ms < 1000.0) { std::snprintf(buf, sizeof(buf), "%.0f ms", ms); return buf; }
        std::snprintf(buf, sizeof(buf), "%.2f s", ms / 1000.0);
        return buf;
    }

    static std::string size_text(uint64_t bytes) {
        char buf[32];
        if (bytes < 1024) { std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes)); return buf; }
        if (bytes < 1024ull * 1024) { std::snprintf(buf, sizeof(buf), "%.1f KiB", bytes / 1024.0); return buf; }
        std::snprintf(buf, sizeof(buf), "%.1f MiB", bytes / (1024.0 * 1024.0));
        return buf;
    }

    static std::string mib_text(uint64_t bytes) {
        char buf[32];
        const double mib = bytes / (1024.0 * 1024.0);
        std::snprintf(buf, sizeof(buf), mib < 10.0 ? "%.1f MiB" : "%.0f MiB", mib);
        return buf;
    }

    static std::string join(const std::vector<std::string>& parts, const std::string& sep) {
        std::string out;
        for (size_t i = 0; i < parts.size(); ++i) out += (i ? sep : std::string()) + parts[i];
        return out;
    }

    static size_t cols(const std::string& text) {
        size_t count = 0;
        for (unsigned char c : text) if ((c & 0xC0) != 0x80) ++count;
        return count;
    }

    static std::string pad(const std::string& text, size_t width) {
        const size_t have = cols(text);
        return have >= width ? text : text + std::string(width - have, ' ');
    }

    static std::string ellipsize(const std::string& text, size_t width) {
        if (cols(text) <= width) return text;
        if (width <= 3) return std::string(width, '.');
        std::string out;
        size_t count = 0;
        for (size_t i = 0; i < text.size(); ++i) {
            if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) {
                if (count == width - 3) break;
                ++count;
            }
            out += text[i];
        }
        return out + "...";
    }

    std::string paint(const char* code, const std::string& text) const {
        if (!live_) return text;
        return std::string("\x1b[") + code + "m" + text + "\x1b[0m";
    }

    MemorySample sample() const { return probe_ ? probe_() : MemorySample{}; }

    int forward(const char* data, std::streamsize count) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (drawn_lines_ > 0) {
            raw_write("\r\x1b[" + std::to_string(drawn_lines_) + "A\x1b[J");
            drawn_lines_ = 0;
        }
        guard_.target->sputn(data, count);
        if (count > 0) at_line_start_ = data[count - 1] == '\n';
        return static_cast<int>(count);
    }

    void raw_write(const std::string& text) {
        if (!orig_ || text.empty()) return;
        orig_->sputn(text.data(), static_cast<std::streamsize>(text.size()));
        orig_->pubsync();
    }

    void query_size() {
        winsize ws{};
        width_ = 80;
        height_ = 24;
        if (::ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0) {
            if (ws.ws_col != 0) width_ = ws.ws_col;
            if (ws.ws_row != 0) height_ = ws.ws_row;
        }
        cols_ = static_cast<size_t>(std::max(50, std::min(90, width_ - 1)));
    }

    std::string row_text(int stage) {
        const Row& r = rows_[stage - 1];
        std::string out = "  ";
        size_t vis = 2;
        auto add = [&](const std::string& text, const char* color) {
            out += color ? paint(color, text) : text;
            vis += cols(text);
        };
        add("[" + std::to_string(stage) + "/" + std::to_string(kStages) + "] ", "2");
        const bool lit = r.state == State::Active || r.state == State::Done || r.state == State::Failed;
        add(pad(r.name, 14), lit ? "1" : "2");

        std::string metrics;
        std::string time_text;
        switch (r.state) {
            case State::Waiting: add(pad("waiting", 8), "2"); break;
            case State::Skipped: add(pad("skipped", 8), "2"); break;
            case State::Done:
                add(pad("ok", 8), "32");
                metrics = join(r.parts, "   ");
                time_text = ms_text(r.ms);
                break;
            case State::Failed:
                add(pad("FAILED", 8), "1;31");
                metrics = join(r.parts, "   ");
                time_text = ms_text(r.ms);
                break;
            case State::Active: {
                static const char spin[] = {'|', '/', '-', '\\'};
                add(pad(std::string(1, spin[spin_ % 4]), 8), "36");
                time_text = ms_text(elapsed_ms(r.started));
                break;
            }
        }
        const size_t time_cols = time_text.size();
        const size_t reserve = time_cols ? time_cols + 2 : 0;
        if (r.state == State::Active) {
            const size_t barw = static_cast<size_t>(std::max<long>(8, std::min<long>(22, static_cast<long>(cols_) - 72)));
            if (r.fraction >= 0) {
                const size_t fill = static_cast<size_t>(r.fraction * barw + 0.5);
                add("[", "2");
                add(std::string(fill, '#'), "36");
                add(std::string(barw - fill, '-'), "2");
                add("] ", "2");
                char pct[16];
                std::snprintf(pct, sizeof(pct), "%3d%%  ", static_cast<int>(r.fraction * 100.0 + 0.5));
                add(pct, nullptr);
            }
            const size_t room = cols_ > vis + reserve ? cols_ - vis - reserve : 0;
            add(ellipsize(r.live, room), nullptr);
        } else {
            const size_t room = cols_ > vis + reserve ? cols_ - vis - reserve : 0;
            add(ellipsize(metrics, room), nullptr);
        }
        if (!time_text.empty()) {
            const size_t gap = cols_ > vis + time_cols ? cols_ - vis - time_cols : 1;
            add(std::string(gap, ' '), nullptr);
            add(time_text, "2");
        }
        return out;
    }

    std::string plain_row(int stage) const {
        const Row& r = rows_[stage - 1];
        std::string out = "[build " + std::to_string(stage) + "/" + std::to_string(kStages) + "] " + pad(r.name, 12) +
                          "  " + (r.state == State::Failed ? "FAILED" : "ok");
        std::string tail = join(r.parts, ", ");
        if (!tail.empty()) tail += ", ";
        return out + "  " + tail + ms_text(r.ms);
    }

    std::string memory_line() {
        const MemorySample mem = sample();
        const uint64_t peak = std::max(mem.peak, mem.now);
        const std::string limit = mem.budget != 0 ? "of " + mib_text(mem.budget) : std::string("no limit");
        const std::vector<std::string> variants = {
            mib_text(mem.now) + " now, " + mib_text(peak) + " peak, " + limit,
            mib_text(mem.now) + " now, " + mib_text(peak) + " peak",
            mib_text(mem.now)};
        const size_t fixed = 2 + 6 + 2 + 2 + 2;
        std::string text = variants.back();
        size_t barw = 0;
        for (const auto& variant : variants) {
            const size_t room = cols_ > fixed + cols(variant) ? cols_ - fixed - cols(variant) : 0;
            if (room >= 8) { text = variant; barw = std::min<size_t>(22, room); break; }
        }
        std::string line = "  " + paint("2", "memory") + "  ";
        if (barw != 0) {
            size_t fill = 0;
            const uint64_t scale = mem.budget != 0 ? mem.budget : std::max<uint64_t>(peak, 1);
            if (mem.now > 0)
                fill = std::min<size_t>(barw, std::max<size_t>(1, static_cast<size_t>(static_cast<double>(mem.now) / scale * barw + 0.999)));
            line += paint("2", "[") + paint("36", std::string(fill, '#')) + paint("2", std::string(barw - fill, '-') + "]") + "  ";
        } else {
            text = ellipsize(text, cols_ > 10 ? cols_ - 10 : 1);
        }
        return line + text;
    }

    std::vector<std::string> region_lines() {
        std::vector<std::string> lines;
        size_t cap = static_cast<size_t>(std::max(0, std::min(10, (height_ - 20) / 2)));
        for (int s = 1; s <= kStages; ++s) {
            lines.push_back(row_text(s));
            const Row& r = rows_[s - 1];
            const size_t shown = final_ ? r.details.size() : std::min(cap, r.details.size());
            for (size_t i = 0; i < shown; ++i) {
                const bool last = i + 1 == r.details.size();
                const std::string branch = last ? "`-- " : "|-- ";
                lines.push_back("        " + paint("2", branch) + ellipsize(r.details[i], cols_ > 12 ? cols_ - 12 : 1));
            }
            if (shown < r.details.size())
                lines.push_back("        " + paint("2", "`-- ") + "... " + std::to_string(r.details.size() - shown) + " more");
            if (s == 5 && r.state != State::Waiting && r.state != State::Skipped) {
                const std::string name = backend_.empty() ? "selecting" : backend_;
                const double ms = r.state == State::Active ? elapsed_ms(r.started) : r.ms;
                lines.push_back("  " + paint("2", "[Backend] :") + " " + name);
                lines.push_back("  " + paint("2", "[Backend] :") + " elapsed " + ms_text(ms));
            }
        }
        lines.push_back("");
        lines.push_back(memory_line());
        return lines;
    }

    void draw_locked() {
        if (!orig_ || held_) return;
        query_size();
        if (!at_line_start_) { raw_write("\n"); at_line_start_ = true; }
        const std::vector<std::string> lines = region_lines();
        std::string out;
        if (drawn_lines_ > 0) out += "\r\x1b[" + std::to_string(drawn_lines_) + "A";
        for (const auto& line : lines) out += "\r\x1b[2K" + line + "\n";
        out += "\x1b[J";
        raw_write(out);
        drawn_lines_ = static_cast<int>(lines.size());
    }

    void tick_loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_) {
            cv_.wait_for(lock, std::chrono::milliseconds(90));
            if (stop_) break;
            if (!finished_ && at_line_start_ && (active_ != 0 || drawn_lines_ == 0)) {
                ++spin_;
                draw_locked();
            }
        }
    }

    std::string success_text(const Summary& summary, double total, const MemorySample& mem) {
        std::string out = "\n  " + paint("1;32", "[BUILD SUCCESS]");
        if (!summary.output.empty()) out += "    " + summary.output + "    " + size_text(summary.output_bytes);
        out += "    total " + ms_text(total) + "    peak " + mib_text(std::max(mem.peak, mem.now)) + "\n";
        if (summary.run_mode) return out + "\n";
        double longest = 0;
        for (const auto& r : rows_) longest = std::max(longest, r.ms);
        static const char* labels[kStages] = {"read", "syntax", "resolve", "bytecode", "native", "write"};
        std::string first, second;
        for (int i = 0; i < kStages; ++i) {
            const double bar_max = cols_ >= 84 ? 16.0 : 6.0;
            const size_t width = longest > 0 ? std::max<size_t>(1, static_cast<size_t>(bar_max * rows_[i].ms / longest + 0.5)) : 1;
            char value[16];
            std::snprintf(value, sizeof(value), "%.0f", rows_[i].ms);
            std::string cell = std::string(labels[i]) + " " + paint("36", std::string(width, '#')) + " " + value;
            std::string& target = i < 4 ? first : second;
            target += (target.empty() ? "" : "   ") + cell;
        }
        out += "\n  " + paint("2", "stage times") + "   " + first + "\n";
        out += "                " + second + "\n";
        out += "\n";
        if (!summary.native_text.empty()) out += "  " + paint("2", "native") + "        " + summary.native_text + "\n";
        out += "  " + paint("2", "warnings") + "      " + std::to_string(warnings_) +
               (warnings_ > 0 ? "   (shown above)" : "") + "\n";
        return out;
    }

    void close_failed() {
        std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
        int failing = active_;
        if (failing == 0) {
            for (int i = 0; i < kStages; ++i) {
                if (rows_[i].state == State::Waiting) { failing = i + 1; break; }
            }
        }
        if (failing == 0) failing = kStages;
        const size_t errors = std::max<size_t>(errors_, 1);
        for (int i = 0; i < kStages; ++i) {
            Row& r = rows_[i];
            if (i + 1 == failing) {
                r.ms = elapsed_ms(r.started);
                r.state = State::Failed;
                r.parts = {plural(errors, "error")};
                r.fraction = -1;
            } else if (r.state == State::Waiting || r.state == State::Active) {
                r.state = State::Skipped;
            }
        }
        const double total = elapsed_ms(begin_);
        BuildLog::instance().mark_failed();
        std::string log_line;
        if (BuildLog::instance().active() && !BuildLog::instance().path().empty()) {
            log_line = BuildLog::instance().path();
            BuildLog::instance().mark_path_reported();
        }
        const std::string failed = "BUILD FAILED";
        std::string tail;
        if (live_) {
            final_ = true;
            draw_locked();
            tail += "\n  " + paint("1;31", ":(") + "\n";
            tail += "  " + paint("1;31", "[" + failed + "]") + "    " + plural(errors, "error") + ", " +
                    plural(warnings_, "warning") + "    stopped at stage " + std::to_string(failing) + "    in " +
                    ms_text(total) + "\n";
            if (!log_line.empty()) tail += "  log: " + log_line + "\n";
            tail += "\n";
        } else if (plain_lines_) {
            tail += plain_row(failing) + "\n";
            tail += "[build failed] stopped at stage " + std::to_string(failing) + ", " + plural(errors, "error") + ", " +
                    plural(warnings_, "warning") + ", " + ms_text(total) + "\n";
            if (!log_line.empty()) tail += "log: " + log_line + "\n";
        }
        if (std::uncaught_exceptions() > 0) {
            pending_tail() = tail;
        } else if (live_) {
            raw_write(tail);
        } else {
            std::cerr << tail;
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        if (ticker_.joinable()) ticker_.join();
        std::lock_guard<std::mutex> lock(mutex_);
        if (intercepting_) {
            std::cerr.rdbuf(orig_);
            intercepting_ = false;
        }
        drawn_lines_ = 0;
    }

    bool verbose_;
    bool plain_lines_;
    bool live_ = false;
    Clock::time_point begin_;
    GuardBuf guard_;
    std::streambuf* orig_ = nullptr;
    bool intercepting_ = false;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread ticker_;
    bool stop_ = false;
    bool finished_ = false;
    bool final_ = false;
    bool held_ = false;
    bool at_line_start_ = true;
    int drawn_lines_ = 0;
    int active_ = 0;
    unsigned spin_ = 0;
    int width_ = 80;
    int height_ = 24;
    size_t cols_ = 79;
    size_t errors_ = 0;
    size_t warnings_ = 0;
    std::string backend_;
    std::function<MemorySample()> probe_;
    Row rows_[kStages];
};

}
