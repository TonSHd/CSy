#include "ai_gemm_internal.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <unistd.h>

#if defined(__x86_64__) && defined(__linux__)
#include <cpuid.h>
#endif

namespace csy {
namespace aik {

namespace {

constexpr const char* kTuneFileName = "ai_tune_v1.txt";

std::string squeeze(const std::string& text) {
    std::string out;
    bool space = false;
    for (const char ch : text) {
        if (ch == ' ' || ch == '\t' || ch == '\0') {
            space = !out.empty();
        } else {
            if (space) out.push_back(' ');
            space = false;
            out.push_back(ch);
        }
    }
    return out;
}

bool parse_isa(const std::string& name, Isa& isa) {
    if (name == "avx2") isa = Isa::Avx2;
    else if (name == "avx512") isa = Isa::Avx512;
    else return false;
    return true;
}

bool entry_is_sane(const TuneEntry& e) {
    return e.mr > 0 && e.nr > 0 && e.kc >= 16 && e.kc <= 4096 && e.mc >= e.mr && e.mc <= 8192 &&
           e.mc % e.mr == 0 && e.nc >= e.nr && e.nc <= 16384 && e.nc % e.nr == 0 && e.rate > 0.0 && e.rate < 1e5;
}

bool parse_tuning(std::istream& in, TuneData& out) {
    std::string line;
    if (!std::getline(in, line) || squeeze(line) != "csyc-ai-tune 1") return false;
    bool cpu_ok = false;
    bool isa_ok = false;
    TuneData data;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string key;
        if (!(words >> key)) continue;
        if (key == "cpu") {
            std::string rest;
            std::getline(words, rest);
            cpu_ok = squeeze(rest) == cpu_signature();
        } else if (key == "isa") {
            std::string name;
            isa_ok = (words >> name) && parse_isa(name, data.isa);
        } else if (key == "kernel") {
            TuneEntry e;
            if (!(words >> e.mr >> e.nr >> e.kc >> e.mc >> e.nc >> e.rate) || !entry_is_sane(e)) return false;
            data.entries.push_back(e);
        }
    }
    if (!cpu_ok || !isa_ok || data.entries.empty()) return false;
    data.valid = true;
    out = data;
    return true;
}

}

std::string cpu_signature() {
#if defined(__x86_64__) && defined(__linux__)
    unsigned int max_leaf = 0, b = 0, c = 0, d = 0, a = 0;
    char vendor[13] = {0};
    if (!__get_cpuid(0, &max_leaf, &b, &c, &d)) return "generic";
    std::memcpy(vendor, &b, 4);
    std::memcpy(vendor + 4, &d, 4);
    std::memcpy(vendor + 8, &c, 4);
    __get_cpuid(1, &a, &b, &c, &d);
    unsigned family = (a >> 8) & 0xF;
    unsigned model = (a >> 4) & 0xF;
    if (family == 0xF) family += (a >> 20) & 0xFF;
    if (family == 0x6 || family == 0xF) model += ((a >> 16) & 0xF) << 4;
    char brand[49] = {0};
    unsigned int max_ext = 0;
    __get_cpuid(0x80000000u, &max_ext, &b, &c, &d);
    if (max_ext >= 0x80000004u) {
        for (unsigned i = 0; i < 3; ++i) {
            unsigned int r[4] = {0, 0, 0, 0};
            __get_cpuid(0x80000002u + i, &r[0], &r[1], &r[2], &r[3]);
            std::memcpy(brand + i * 16, r, 16);
        }
    }
    std::ostringstream out;
    out << vendor << '|' << family << '-' << model << '-' << (a & 0xF) << '|'
        << (cpu_supports(Isa::Avx2) ? "avx2" : "") << (cpu_supports(Isa::Avx512) ? "+avx512" : "") << '|'
        << squeeze(brand);
    return squeeze(out.str());
#else
    return "generic";
#endif
}

std::string default_tuning_path() {
    if (const char* env = std::getenv("CSY_AI_TUNE_FILE")) {
        if (*env) return env;
    }
    std::string base;
    if (const char* cache = std::getenv("XDG_CACHE_HOME")) base = cache;
    if (base.empty()) {
        if (const char* home = std::getenv("HOME")) {
            if (*home) base = std::string(home) + "/.cache";
        }
    }
    if (base.empty()) return std::string();
    return base + "/csyc/" + kTuneFileName;
}

TuneData load_tuning() {
    std::vector<std::string> paths;
    if (const char* env = std::getenv("CSY_AI_TUNE_FILE")) {
        if (*env) paths.push_back(env);
    }
    if (paths.empty()) {
        const std::string user = default_tuning_path();
        if (!user.empty()) paths.push_back(user);
        paths.push_back(std::string("/usr/local/share/csyc/") + kTuneFileName);
        paths.push_back(std::string("/usr/share/csyc/") + kTuneFileName);
    }
    for (const std::string& path : paths) {
        std::ifstream file(path);
        if (!file) continue;
        TuneData data;
        if (parse_tuning(file, data)) {
            data.path = path;
            return data;
        }
    }
    return TuneData();
}

bool save_tuning(const TuneData& data, const std::string& path, std::string& error) {
    namespace fs = std::filesystem;
    if (path.empty()) {
        error = "no folder for the tuning file (set HOME or CSY_AI_TUNE_FILE)";
        return false;
    }
    std::error_code ec;
    const fs::path target(path);
    if (target.has_parent_path()) fs::create_directories(target.parent_path(), ec);
    if (ec) {
        error = "cannot create '" + target.parent_path().string() + "': " + ec.message();
        return false;
    }
    const fs::path temp = target.parent_path() / (".ai_tune.new." + std::to_string(static_cast<long>(::getpid())));
    {
        std::ofstream out(temp);
        if (!out) {
            error = "cannot write '" + temp.string() + "'";
            return false;
        }
        out << "csyc-ai-tune 1\n";
        out << "cpu " << cpu_signature() << "\n";
        out << "isa " << (data.isa == Isa::Avx512 ? "avx512" : "avx2") << "\n";
        for (const TuneEntry& e : data.entries) {
            out << "kernel " << e.mr << ' ' << e.nr << ' ' << e.kc << ' ' << e.mc << ' ' << e.nc << ' '
                << std::fixed << std::setprecision(2) << e.rate << "\n";
        }
        out.flush();
        if (!out) {
            error = "cannot write '" + temp.string() + "'";
            return false;
        }
    }
    fs::rename(temp, target, ec);
    if (ec) {
        std::error_code ignore;
        fs::remove(temp, ignore);
        error = "cannot put the tuning file in place as '" + target.string() + "': " + ec.message();
        return false;
    }
    return true;
}

bool autotune(std::ostream& log, const std::string& requested_path, bool quick) {
    const std::string path = requested_path.empty() ? default_tuning_path() : requested_path;
    if (!cpu_supports(Isa::Avx2)) {
        log << "[csy] this machine uses the portable AI kernels, so there is nothing to tune\n";
        return true;
    }
    const std::size_t M = 480, N = 480, K = 1152;
    const int repeats = quick ? 2 : 3;
    std::vector<int> kcs = quick ? std::vector<int>{256} : std::vector<int>{128, 256, 384};
    std::vector<int> mc_mult = quick ? std::vector<int>{8} : std::vector<int>{4, 8, 16};
    std::vector<int> nc_mult = quick ? std::vector<int>{32} : std::vector<int>{16, 32, 64};

    struct Tier {
        Isa isa;
        std::vector<TuneEntry> entries;
        double best = 0.0;
    };
    std::vector<Tier> tiers;
    log << "[csy] tuning the AI kernels for: " << cpu_signature() << "\n";
    for (const Isa isa : {Isa::Avx512, Isa::Avx2}) {
        if (!cpu_supports(isa)) continue;
        Tier tier;
        tier.isa = isa;
        const int count = kernel_variant_count(isa);
        for (int variant = 0; variant < count; ++variant) {
            Kernel base;
            if (!prepare_kernel(isa, variant, base)) continue;
            TuneEntry best;
            best.mr = base.mr;
            best.nr = base.nr;
            for (const int kc : kcs) {
                for (const int mm : mc_mult) {
                    for (const int nm : nc_mult) {
                        Kernel kernel = base;
                        kernel.kc = kc;
                        kernel.mc = base.mr * mm;
                        kernel.nc = base.nr * nm;
                        const double rate = measure_packed(kernel, M, N, K, repeats);
                        if (rate > best.rate) {
                            best.rate = rate;
                            best.kc = kernel.kc;
                            best.mc = kernel.mc;
                            best.nc = kernel.nc;
                        }
                    }
                }
            }
            if (best.rate <= 0.0) continue;
            log << "      " << std::left << std::setw(7) << isa_name(isa) << std::right << std::setw(2) << best.mr << "x"
                << std::left << std::setw(3) << best.nr << std::right << "  kc " << std::setw(3) << best.kc << "  mc "
                << std::setw(4) << best.mc << "  nc " << std::setw(5) << best.nc << "  " << std::fixed
                << std::setprecision(1) << best.rate << " GFLOP/s\n";
            tier.best = std::max(tier.best, best.rate);
            tier.entries.push_back(best);
        }
        if (!tier.entries.empty()) tiers.push_back(tier);
    }
    if (tiers.empty()) {
        log << "[csy] no generated kernel passed its self-check, so the portable kernels stay in use\n";
        return true;
    }
    const Tier* chosen = &tiers[0];
    for (const Tier& t : tiers) {
        if (t.best > chosen->best * 1.02) chosen = &t;
    }
    TuneData data;
    data.valid = true;
    data.isa = chosen->isa;
    data.entries = chosen->entries;
    std::string error;
    if (!save_tuning(data, path, error)) {
        log << "note: the AI kernels were measured but the result could not be saved: " << error << "\n";
        return false;
    }
    log << "[csy] using " << isa_name(chosen->isa) << " kernels; saved the tuning to " << path << "\n";
    return true;
}

}
}
