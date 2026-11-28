#include "ai_gemm_internal.hpp"
#include "ai_pool.hpp"
#include "resource.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace csy {
namespace aik {

namespace {

constexpr std::size_t kPackedMinWork = 16384;
constexpr std::size_t kMaxSharedPackDoubles = std::size_t(1) << 24;
constexpr std::size_t kPanelsPerPackTask = 8;
constexpr std::size_t kShareMinRowTiles = 8;
constexpr double kMinWorkPerThread = 200000.0;
constexpr double kFmaPerMicrosecond = 15000.0;
constexpr double kDispatchWeight = 8.0;

double min_work_per_thread() {
    static const double value = [] {
        if (const char* env = std::getenv("CSY_AI_THREAD_MIN_WORK")) {
            char* end = nullptr;
            const double v = std::strtod(env, &end);
            if (end != env && *end == '\0' && v >= 1.0) return v;
        }
        return std::max(kMinWorkPerThread, pool_dispatch_microseconds() * kFmaPerMicrosecond * kDispatchWeight);
    }();
    return value;
}

unsigned effective_threads(unsigned requested, double work) {
    if (requested <= 1) return 1;
    const double usable = std::floor(work / min_work_per_thread());
    if (usable < 2.0) return 1;
    return static_cast<unsigned>(std::min<double>(requested, usable));
}

void portable_micro(long k, const double* a, const double* b, double* c, long ldc, long accumulate) {
    double acc[4][8] = {};
    for (long p = 0; p < k; ++p) {
        const double* ap = a + p * 4;
        const double* bp = b + p * 8;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 8; ++j) acc[i][j] += ap[i] * bp[j];
        }
    }
    for (int i = 0; i < 4; ++i) {
        double* row = c + i * ldc;
        if (accumulate) {
            for (int j = 0; j < 8; ++j) row[j] = row[j] + acc[i][j];
        } else {
            for (int j = 0; j < 8; ++j) row[j] = acc[i][j];
        }
    }
}

Kernel portable_kernel() {
    Kernel k;
    k.mr = 4;
    k.nr = 8;
    k.kc = 256;
    k.mc = 128;
    k.nc = 512;
    k.fn = portable_micro;
    return k;
}

bool kernel_matches_reference(const Kernel& kernel) {
    const int mr = kernel.mr;
    const int nr = kernel.nr;
    const long depths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 31, 64, 129};
    const long max_depth = 129;
    std::vector<double> a(static_cast<std::size_t>(max_depth * mr));
    std::vector<double> b(static_cast<std::size_t>(max_depth * nr));
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = std::sin(0.7 * static_cast<double>(i) + 0.3) * 3.0;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::cos(0.37 * static_cast<double>(i) + 0.1) * 2.0;
    const long ldc = nr + 3;
    const std::size_t c_size = static_cast<std::size_t>(mr * ldc + 8);
    std::vector<double> c(c_size), before(c_size);
    for (const long depth : depths) {
        for (int accumulate = 0; accumulate < 2; ++accumulate) {
            for (std::size_t i = 0; i < c_size; ++i) before[i] = 1234.5 + static_cast<double>(i) * 0.25;
            c = before;
            kernel.fn(depth, a.data(), b.data(), c.data(), ldc, accumulate);
            std::vector<double> expected = before;
            for (int i = 0; i < mr; ++i) {
                for (int j = 0; j < nr; ++j) {
                    double acc = 0.0;
                    for (long p = 0; p < depth; ++p) {
                        acc = std::fma(a[static_cast<std::size_t>(p * mr + i)],
                                       b[static_cast<std::size_t>(p * nr + j)], acc);
                    }
                    double& slot = expected[static_cast<std::size_t>(i * ldc + j)];
                    slot = accumulate ? acc + slot : acc;
                }
            }
            if (std::memcmp(c.data(), expected.data(), c_size * sizeof(double)) != 0) return false;
        }
    }
    return true;
}

bool close_enough(double value, double reference) {
    if (std::isnan(reference)) return std::isnan(value);
    return std::fabs(value - reference) <= 4e-15 * std::fabs(reference) + 1e-305;
}

bool vec_ops_match_reference(const VecOps& ops) {
    std::vector<double> grid;
    for (int i = -4000; i <= 4000; ++i) grid.push_back(static_cast<double>(i) * 0.0125);
    for (double v : {-800.0, -745.0, -709.0, -40.0, -19.5, 19.5, 40.0, 709.0, 800.0, 1e-300, -1e-300, 1e-12, 0.0}) {
        grid.push_back(v);
    }
    std::vector<double> got = grid;
    ops.sigmoid(got.data(), got.size());
    for (std::size_t i = 0; i < grid.size(); ++i) {
        if (!close_enough(got[i], 1.0 / (1.0 + std::exp(-grid[i])))) return false;
    }
    got = grid;
    ops.tanh_fn(got.data(), got.size());
    for (std::size_t i = 0; i < grid.size(); ++i) {
        if (!close_enough(got[i], std::tanh(grid[i]))) return false;
    }
    std::vector<double> x(1003), y(1003);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(static_cast<double>(i));
        y[i] = std::cos(static_cast<double>(i) * 0.5);
    }
    for (std::size_t n : {std::size_t(0), std::size_t(1), std::size_t(7), std::size_t(33), std::size_t(1003)}) {
        long double reference = 0.0L;
        for (std::size_t i = 0; i < n; ++i) reference += static_cast<long double>(x[i]) * y[i];
        const double value = ops.dot(x.data(), y.data(), n);
        if (std::fabs(static_cast<long double>(value) - reference) > 1e-12L * (1.0L + std::fabs(reference))) return false;
    }
    return true;
}

struct Candidate {
    int variant = 0;
    int mr = 0;
    int nr = 0;
    double rate = 1.0;
    int kc = 256;
    int mc = 0;
    int nc = 0;
    std::once_flag once;
    bool ready = false;
    std::atomic<bool> disabled{false};
    Kernel kernel;
};

struct State {
    Isa isa = Isa::Portable;
    VecOps vec;
    Kernel portable;
    std::vector<std::unique_ptr<Candidate>> candidates;
    bool tuned = false;
    std::string tuned_from;
};

void default_blocking(Candidate& c) {
    c.kc = 256;
    c.mc = c.mr * std::max(1, 96 / c.mr);
    c.nc = c.nr * std::max(1, 512 / c.nr);
}

bool candidate_ready(Isa isa, Candidate& c) {
    std::call_once(c.once, [&] {
        Kernel kernel;
        if (!generate_kernel(isa, c.variant, kernel)) return;
        kernel.kc = c.kc;
        kernel.mc = c.mc;
        kernel.nc = c.nc;
        if (!kernel_matches_reference(kernel)) return;
        c.kernel = kernel;
        c.ready = true;
    });
    return c.ready && !c.disabled.load(std::memory_order_relaxed);
}

bool adopt(Isa isa, State& state, const TuneData& tuning) {
    if (!cpu_supports(isa)) return false;
    const VecOps ops = vec_ops(isa);
    if (!vec_ops_match_reference(ops)) return false;
    State fresh;
    const int count = kernel_variant_count(isa);
    for (int variant = 0; variant < count; ++variant) {
        std::unique_ptr<Candidate> c(new Candidate());
        c->variant = variant;
        if (!kernel_variant_shape(isa, variant, c->mr, c->nr)) continue;
        c->rate = variant == 0 ? 1.0 : 0.85;
        default_blocking(*c);
        if (tuning.valid && tuning.isa == isa) {
            for (const TuneEntry& e : tuning.entries) {
                if (e.mr == c->mr && e.nr == c->nr) {
                    c->kc = e.kc;
                    c->mc = e.mc;
                    c->nc = e.nc;
                    c->rate = e.rate;
                    fresh.tuned = true;
                }
            }
        }
        fresh.candidates.push_back(std::move(c));
    }
    if (fresh.candidates.empty() || !candidate_ready(isa, *fresh.candidates[0])) return false;
    state.isa = isa;
    state.vec = ops;
    state.candidates = std::move(fresh.candidates);
    state.tuned = fresh.tuned;
    state.tuned_from = fresh.tuned ? tuning.path : std::string();
    return true;
}

State build_state() {
    State state;
    state.portable = portable_kernel();
    state.vec = vec_ops(Isa::Portable);
    const char* forced = std::getenv("CSY_AI_ISA");
    const std::string choice = forced ? forced : "";
    if (choice == "portable") return state;
    const TuneData tuning = (choice.empty() || choice == "avx2" || choice == "avx512") ? load_tuning() : TuneData();
    std::vector<Isa> order;
    if (choice == "avx2") order = {Isa::Avx2};
    else if (choice == "avx512") order = {Isa::Avx512, Isa::Avx2};
    else if (tuning.valid && tuning.isa == Isa::Avx2) order = {Isa::Avx2, Isa::Avx512};
    else order = {Isa::Avx512, Isa::Avx2};
    for (const Isa isa : order) {
        if (adopt(isa, state, tuning)) return state;
    }
    return state;
}

State& mutable_state() {
    static State instance = build_state();
    return instance;
}

const State& state() { return mutable_state(); }

const Kernel& choose_kernel(const State& st, std::size_t m, std::size_t n, std::size_t k) {
    if (st.candidates.empty()) return st.portable;
    for (;;) {
        Candidate* best = nullptr;
        double best_cost = 0.0;
        for (const auto& c : st.candidates) {
            if (c->disabled.load(std::memory_order_relaxed)) continue;
            const double padded = static_cast<double>((m + c->mr - 1) / c->mr * c->mr) *
                                  static_cast<double>((n + c->nr - 1) / c->nr * c->nr);
            const double cost = padded * static_cast<double>(k) / c->rate;
            if (!best || cost < best_cost) {
                best = c.get();
                best_cost = cost;
            }
        }
        if (!best) return st.portable;
        if (candidate_ready(st.isa, *best)) return best->kernel;
        best->disabled.store(true, std::memory_order_relaxed);
    }
}

void activate_values(Act kind, double* values, std::size_t count) {
    switch (kind) {
        case Act::Linear:
            return;
        case Act::Relu:
            for (std::size_t i = 0; i < count; ++i) {
                const double x = values[i];
                values[i] = x > 0.0 ? x : (x != x ? x : 0.0);
            }
            return;
        case Act::Sigmoid:
            state().vec.sigmoid(values, count);
            return;
        case Act::Tanh:
            state().vec.tanh_fn(values, count);
            return;
    }
}

void apply_epilogue(const Epilogue& ep, double* c, std::ptrdiff_t ldc, std::size_t rows, std::size_t cols,
                    std::size_t col0, double* param) {
    for (std::size_t r = 0; r < rows; ++r) {
        double* row = c + static_cast<std::ptrdiff_t>(r) * ldc;
        if (ep.bias) {
            const double* bias = ep.bias + col0;
            for (std::size_t q = 0; q < cols; ++q) row[q] += bias[q];
        }
        if (ep.act != Act::Linear) activate_values(ep.act, row, cols);
        if (param) {
            double* prow = param + static_cast<std::ptrdiff_t>(r) * ldc;
            const double rate = ep.sgd_rate;
            for (std::size_t q = 0; q < cols; ++q) prow[q] -= rate * row[q];
        }
    }
}

struct PackBuffers {
    double* a_ptr = nullptr;
    std::size_t a_cap = 0;
    double* b_ptr = nullptr;
    std::size_t b_cap = 0;
    double* s_ptr = nullptr;
    std::size_t s_cap = 0;
    ~PackBuffers() {
        std::free(a_ptr);
        std::free(b_ptr);
        std::free(s_ptr);
    }
    static double* grow(double*& ptr, std::size_t& cap, std::size_t count) {
        if (count > cap) {
            const std::size_t bytes = (count * sizeof(double) + 63) / 64 * 64;
            void* fresh = std::aligned_alloc(64, bytes);
            if (!fresh) throw std::bad_alloc();
            std::free(ptr);
            ptr = static_cast<double*>(fresh);
            cap = count;
        }
        return ptr;
    }
    double* a(std::size_t count) { return grow(a_ptr, a_cap, count); }
    double* b(std::size_t count) { return grow(b_ptr, b_cap, count); }
    double* shared(std::size_t count) { return grow(s_ptr, s_cap, count); }
};

PackBuffers& pack_buffers() {
    static thread_local PackBuffers buffers;
    return buffers;
}

void pack_a(const Kernel& kernel, const double* a, std::ptrdiff_t rsa, std::ptrdiff_t csa,
            std::size_t mc, std::size_t kc, double* out) {
    const std::size_t mr = static_cast<std::size_t>(kernel.mr);
    for (std::size_t i0 = 0; i0 < mc; i0 += mr) {
        const std::size_t rows = std::min(mr, mc - i0);
        double* dst = out + (i0 / mr) * kc * mr;
        if (csa == 1) {
            for (std::size_t i = 0; i < rows; ++i) {
                const double* src = a + static_cast<std::ptrdiff_t>(i0 + i) * rsa;
                for (std::size_t p = 0; p < kc; ++p) dst[p * mr + i] = src[p];
            }
        } else {
            for (std::size_t p = 0; p < kc; ++p) {
                for (std::size_t i = 0; i < rows; ++i) {
                    dst[p * mr + i] = a[static_cast<std::ptrdiff_t>(i0 + i) * rsa + static_cast<std::ptrdiff_t>(p) * csa];
                }
            }
        }
        if (rows < mr) {
            for (std::size_t p = 0; p < kc; ++p) {
                for (std::size_t i = rows; i < mr; ++i) dst[p * mr + i] = 0.0;
            }
        }
    }
}

void pack_b(const Kernel& kernel, const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
            std::size_t nc, std::size_t kc, double* out) {
    const std::size_t nr = static_cast<std::size_t>(kernel.nr);
    for (std::size_t j0 = 0; j0 < nc; j0 += nr) {
        const std::size_t cols = std::min(nr, nc - j0);
        double* dst = out + (j0 / nr) * kc * nr;
        for (std::size_t p = 0; p < kc; ++p) {
            double* row = dst + p * nr;
            const double* src = b + static_cast<std::ptrdiff_t>(p) * rsb;
            if (csb == 1) {
                std::memcpy(row, src + j0, cols * sizeof(double));
            } else {
                for (std::size_t j = 0; j < cols; ++j) row[j] = src[static_cast<std::ptrdiff_t>(j0 + j) * csb];
            }
            for (std::size_t j = cols; j < nr; ++j) row[j] = 0.0;
        }
    }
}

void gemm_simple(std::size_t m, std::size_t n, std::size_t k,
                 const double* a, std::ptrdiff_t rsa, std::ptrdiff_t csa,
                 const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
                 double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads, const Epilogue& ep) {
    const auto rows = [&](std::size_t i0, std::size_t i1) {
        for (std::size_t i = i0; i < i1; ++i) {
            double* crow = c + static_cast<std::ptrdiff_t>(i) * ldc;
            if (!accumulate) std::fill(crow, crow + n, 0.0);
            for (std::size_t p = 0; p < k; ++p) {
                const double scale = a[static_cast<std::ptrdiff_t>(i) * rsa + static_cast<std::ptrdiff_t>(p) * csa];
                const double* brow = b + static_cast<std::ptrdiff_t>(p) * rsb;
                if (csb == 1) {
                    for (std::size_t j = 0; j < n; ++j) crow[j] += scale * brow[j];
                } else {
                    for (std::size_t j = 0; j < n; ++j) crow[j] += scale * brow[static_cast<std::ptrdiff_t>(j) * csb];
                }
            }
            if (ep.active()) {
                apply_epilogue(ep, crow, ldc, 1, n, 0,
                               ep.sgd_param ? ep.sgd_param + static_cast<std::ptrdiff_t>(i) * ldc : nullptr);
            }
        }
    };
    const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    constexpr std::size_t kRowsPerBlock = 8;
    const std::size_t blocks = (m + kRowsPerBlock - 1) / kRowsPerBlock;
    const unsigned use = effective_threads(threads, work);
    if (use <= 1 || blocks < 2) {
        rows(0, m);
        return;
    }
    parallel_for(blocks, std::min<std::size_t>(use, blocks), [&](std::size_t blk) {
        rows(blk * kRowsPerBlock, std::min(m, (blk + 1) * kRowsPerBlock));
    });
}

void narrow_epilogue(const Epilogue& ep, double* c, std::ptrdiff_t ldc, std::size_t rows, std::size_t n,
                     std::size_t first_row) {
    for (std::size_t r = 0; r < rows; ++r) {
        double* row = c + static_cast<std::ptrdiff_t>(r) * ldc;
        apply_epilogue(ep, row, ldc, 1, n, 0,
                       ep.sgd_param ? ep.sgd_param + static_cast<std::ptrdiff_t>(first_row + r) * ldc : nullptr);
    }
}

void gemm_narrow_dot(const VecOps& vec, std::size_t m, std::size_t n, std::size_t k,
                     const double* a, std::ptrdiff_t rsa,
                     const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
                     double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads, const Epilogue& ep) {
    const double* columns[8];
    static thread_local std::vector<double> gathered;
    if (rsb == 1) {
        for (std::size_t j = 0; j < n; ++j) columns[j] = b + static_cast<std::ptrdiff_t>(j) * csb;
    } else {
        gathered.resize(n * k);
        for (std::size_t j = 0; j < n; ++j) {
            double* dst = gathered.data() + j * k;
            for (std::size_t p = 0; p < k; ++p) dst[p] = b[static_cast<std::ptrdiff_t>(p) * rsb + static_cast<std::ptrdiff_t>(j) * csb];
            columns[j] = dst;
        }
    }
    constexpr std::size_t kRowsPerTask = 64;
    const std::size_t tasks = (m + kRowsPerTask - 1) / kRowsPerTask;
    const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const unsigned use = effective_threads(threads, work);
    const auto body = [&](std::size_t task) {
        const std::size_t i0 = task * kRowsPerTask;
        const std::size_t i1 = std::min(m, i0 + kRowsPerTask);
        vec.dot_rows(i1 - i0, n, k, a + static_cast<std::ptrdiff_t>(i0) * rsa, rsa, columns,
                     c + static_cast<std::ptrdiff_t>(i0) * ldc, ldc, accumulate);
        if (ep.active()) narrow_epilogue(ep, c + static_cast<std::ptrdiff_t>(i0) * ldc, ldc, i1 - i0, n, i0);
    };
    if (use <= 1 || tasks < 2) {
        for (std::size_t t = 0; t < tasks; ++t) body(t);
        return;
    }
    parallel_for(tasks, std::min<std::size_t>(use, tasks), body);
}

void gemm_narrow_axpy(const VecOps& vec, std::size_t m, std::size_t n, std::size_t k,
                      const double* a, std::ptrdiff_t csa,
                      const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
                      double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads, const Epilogue& ep) {
    constexpr std::size_t kRowsPerTask = 256;
    const std::size_t tasks = (m + kRowsPerTask - 1) / kRowsPerTask;
    const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const unsigned use = effective_threads(threads, work);
    const auto body = [&](std::size_t task) {
        const std::size_t i0 = task * kRowsPerTask;
        const std::size_t i1 = std::min(m, i0 + kRowsPerTask);
        vec.axpy_columns(i1 - i0, n, k, a + i0, csa, b, rsb, csb, c + static_cast<std::ptrdiff_t>(i0) * ldc, ldc, accumulate);
        if (ep.active()) narrow_epilogue(ep, c + static_cast<std::ptrdiff_t>(i0) * ldc, ldc, i1 - i0, n, i0);
    };
    if (use <= 1 || tasks < 2) {
        for (std::size_t t = 0; t < tasks; ++t) body(t);
        return;
    }
    parallel_for(tasks, std::min<std::size_t>(use, tasks), body);
}

void gemm_packed(const Kernel& kernel, std::size_t m, std::size_t n, std::size_t k,
                 const double* a, std::ptrdiff_t rsa, std::ptrdiff_t csa,
                 const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
                 double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads, const Epilogue& ep) {
    const std::size_t mr = static_cast<std::size_t>(kernel.mr);
    const std::size_t nr = static_cast<std::size_t>(kernel.nr);
    std::size_t mc = static_cast<std::size_t>(kernel.mc);
    std::size_t nc = static_cast<std::size_t>(kernel.nc);
    const std::size_t kc_max = static_cast<std::size_t>(kernel.kc);
    const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const unsigned use = effective_threads(threads, work);
    if (use > 1) {
        for (;;) {
            const std::size_t have = ((m + mc - 1) / mc) * ((n + nc - 1) / nc);
            if (have >= 2 * static_cast<std::size_t>(use)) break;
            const std::size_t panels_m = mc / mr;
            const std::size_t panels_n = nc / nr;
            if (panels_m >= panels_n && panels_m > 1) mc = (panels_m + 1) / 2 * mr;
            else if (panels_n > 1) nc = (panels_n + 1) / 2 * nr;
            else break;
        }
    }
    const std::size_t tiles_m = (m + mc - 1) / mc;
    const std::size_t tiles_n = (n + nc - 1) / nc;
    const std::size_t tasks = tiles_m * tiles_n;
    const std::size_t n_panels = (n + nr - 1) / nr;
    const std::size_t padded_n = n_panels * nr;
    const bool share_b = tiles_m >= kShareMinRowTiles && k * padded_n <= kMaxSharedPackDoubles;
    double* shared_b = nullptr;
    if (share_b) {
        shared_b = pack_buffers().shared(k * padded_n);
        const std::size_t pblocks = (k + kc_max - 1) / kc_max;
        const std::size_t chunks = (n_panels + kPanelsPerPackTask - 1) / kPanelsPerPackTask;
        const auto pack_task = [&](std::size_t t) {
            const std::size_t p0 = (t / chunks) * kc_max;
            const std::size_t kcur = std::min(kc_max, k - p0);
            const std::size_t first_panel = (t % chunks) * kPanelsPerPackTask;
            const std::size_t columns = std::min(kPanelsPerPackTask * nr, n - first_panel * nr);
            pack_b(kernel, b + static_cast<std::ptrdiff_t>(p0) * rsb + static_cast<std::ptrdiff_t>(first_panel * nr) * csb,
                   rsb, csb, columns, kcur, shared_b + p0 * padded_n + first_panel * kcur * nr);
        };
        const std::size_t pack_tasks = pblocks * chunks;
        if (use <= 1 || pack_tasks < 2) {
            for (std::size_t t = 0; t < pack_tasks; ++t) pack_task(t);
        } else {
            parallel_for(pack_tasks, std::min<std::size_t>(use, pack_tasks), pack_task);
        }
    }
    const auto run = [&](std::size_t task) {
        const std::size_t i0 = (task % tiles_m) * mc;
        const std::size_t j0 = (task / tiles_m) * nc;
        const std::size_t mcur = std::min(mc, m - i0);
        const std::size_t ncur = std::min(nc, n - j0);
        PackBuffers& buffers = pack_buffers();
        double* apack = buffers.a((mcur + mr - 1) / mr * mr * std::min(kc_max, k));
        double* bpack = share_b ? nullptr : buffers.b((ncur + nr - 1) / nr * nr * std::min(kc_max, k));
        for (std::size_t p0 = 0; p0 < k; p0 += kc_max) {
            const std::size_t kcur = std::min(kc_max, k - p0);
            if (!share_b) {
                pack_b(kernel, b + static_cast<std::ptrdiff_t>(p0) * rsb + static_cast<std::ptrdiff_t>(j0) * csb,
                       rsb, csb, ncur, kcur, bpack);
            }
            const double* bblock = share_b ? shared_b + p0 * padded_n + (j0 / nr) * kcur * nr : bpack;
            pack_a(kernel, a + static_cast<std::ptrdiff_t>(i0) * rsa + static_cast<std::ptrdiff_t>(p0) * csa,
                   rsa, csa, mcur, kcur, apack);
            const bool overwrite = p0 == 0 && !accumulate;
            const bool last = p0 + kcur == k;
            for (std::size_t jr = 0; jr < ncur; jr += nr) {
                const std::size_t cols = std::min(nr, ncur - jr);
                const double* bpanel = bblock + (jr / nr) * kcur * nr;
                for (std::size_t ir = 0; ir < mcur; ir += mr) {
                    const std::size_t rows = std::min(mr, mcur - ir);
                    const double* apanel = apack + (ir / mr) * kcur * mr;
                    double* ctile = c + static_cast<std::ptrdiff_t>(i0 + ir) * ldc + static_cast<std::ptrdiff_t>(j0 + jr);
                    if (rows == mr && cols == nr) {
                        kernel.fn(static_cast<long>(kcur), apanel, bpanel, ctile, static_cast<long>(ldc), overwrite ? 0 : 1);
                        if (last && ep.active()) {
                            apply_epilogue(ep, ctile, ldc, rows, cols, j0 + jr,
                                           ep.sgd_param ? ep.sgd_param + (ctile - c) : nullptr);
                        }
                    } else {
                        alignas(64) double tile[256];
                        kernel.fn(static_cast<long>(kcur), apanel, bpanel, tile, static_cast<long>(nr), 0);
                        for (std::size_t r = 0; r < rows; ++r) {
                            double* dst = ctile + static_cast<std::ptrdiff_t>(r) * ldc;
                            const double* src = tile + r * nr;
                            if (overwrite) {
                                for (std::size_t q = 0; q < cols; ++q) dst[q] = src[q];
                            } else {
                                for (std::size_t q = 0; q < cols; ++q) dst[q] = dst[q] + src[q];
                            }
                        }
                        if (last && ep.active()) {
                            apply_epilogue(ep, ctile, ldc, rows, cols, j0 + jr,
                                           ep.sgd_param ? ep.sgd_param + (ctile - c) : nullptr);
                        }
                    }
                }
            }
        }
    };
    if (use <= 1 || tasks < 2) {
        for (std::size_t t = 0; t < tasks; ++t) run(t);
        return;
    }
    parallel_for(tasks, std::min<std::size_t>(use, tasks), run);
}

}

bool prepare_kernel(Isa isa, int variant, Kernel& out) {
    Candidate c;
    c.variant = variant;
    if (!kernel_variant_shape(isa, variant, c.mr, c.nr)) return false;
    default_blocking(c);
    Kernel kernel;
    if (!generate_kernel(isa, variant, kernel)) return false;
    kernel.kc = c.kc;
    kernel.mc = c.mc;
    kernel.nc = c.nc;
    if (!kernel_matches_reference(kernel)) return false;
    out = kernel;
    return true;
}

double measure_packed(const Kernel& kernel, std::size_t m, std::size_t n, std::size_t k, int repeats) {
    std::vector<double> a(m * k), b(k * n), c(m * n);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<double>((i * 7) % 13) * 0.125 - 0.75;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<double>((i * 5) % 11) * 0.125 - 0.6;
    double best = 1e30;
    for (int r = 0; r < repeats + 1; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        gemm_packed(kernel, m, n, k, a.data(), static_cast<std::ptrdiff_t>(k), 1, b.data(),
                    static_cast<std::ptrdiff_t>(n), 1, c.data(), static_cast<std::ptrdiff_t>(n), false, 1, Epilogue());
        const auto t1 = std::chrono::steady_clock::now();
        if (r > 0) best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) / best / 1e9;
}

std::string kernel_summary() {
    const State& st = state();
    std::string text = isa_name(st.isa);
    if (st.isa == Isa::Portable) return text + ", no generated kernels";
    text += st.tuned ? ", tuned for this CPU (" + st.tuned_from + ")" : ", default settings (run 'csyc tune' to tune)";
    return text;
}

unsigned usable_threads(unsigned requested, double work) { return effective_threads(requested, work); }

unsigned default_thread_count() { return default_pool_threads(); }

Isa active_isa() { return state().isa; }

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::Avx512: return "avx512";
        case Isa::Avx2: return "avx2";
        case Isa::Portable: return "portable";
    }
    return "portable";
}

void gemm(std::size_t m, std::size_t n, std::size_t k,
          const double* a, std::ptrdiff_t rsa, std::ptrdiff_t csa,
          const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
          double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads) {
    gemm(m, n, k, a, rsa, csa, b, rsb, csb, c, ldc, accumulate, threads, Epilogue());
}

void gemm(std::size_t m, std::size_t n, std::size_t k,
          const double* a, std::ptrdiff_t rsa, std::ptrdiff_t csa,
          const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
          double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads,
          const Epilogue& epilogue) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
        for (std::size_t i = 0; i < m; ++i) {
            double* row = c + static_cast<std::ptrdiff_t>(i) * ldc;
            if (!accumulate) std::fill(row, row + n, 0.0);
            if (epilogue.active()) {
                apply_epilogue(epilogue, row, ldc, 1, n, 0,
                               epilogue.sgd_param ? epilogue.sgd_param + static_cast<std::ptrdiff_t>(i) * ldc : nullptr);
            }
        }
        return;
    }
    const State& current = state();
    const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    if (n < 8 && work >= static_cast<double>(kPackedMinWork)) {
        if (csa == 1 && k >= 16) {
            gemm_narrow_dot(current.vec, m, n, k, a, rsa, b, rsb, csb, c, ldc, accumulate, threads, epilogue);
            return;
        }
        if (rsa == 1 && m >= 8) {
            gemm_narrow_axpy(current.vec, m, n, k, a, csa, b, rsb, csb, c, ldc, accumulate, threads, epilogue);
            return;
        }
    }
    if (m < 4 || n < 8 || work < static_cast<double>(kPackedMinWork)) {
        gemm_simple(m, n, k, a, rsa, csa, b, rsb, csb, c, ldc, accumulate, threads, epilogue);
        return;
    }
    gemm_packed(choose_kernel(current, m, n, k), m, n, k, a, rsa, csa, b, rsb, csb, c, ldc, accumulate, threads, epilogue);
}

void activate(Act kind, double* values, std::size_t count) {
    activate_values(kind, values, count);
}

double dot(const double* a, const double* b, std::size_t count) {
    return state().vec.dot(a, b, count);
}

}
}
