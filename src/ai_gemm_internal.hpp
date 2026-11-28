#pragma once

#include "ai_gemm.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace csy {
namespace aik {

using MicroFn = void (*)(long k, const double* a, const double* b, double* c, long ldc, long accumulate);

struct Kernel {
    int mr = 0;
    int nr = 0;
    int kc = 0;
    int mc = 0;
    int nc = 0;
    MicroFn fn = nullptr;
};

struct VecOps {
    void (*sigmoid)(double*, std::size_t) = nullptr;
    void (*tanh_fn)(double*, std::size_t) = nullptr;
    double (*dot)(const double*, const double*, std::size_t) = nullptr;
    void (*dot_rows)(std::size_t rows, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t lda,
                     const double* const* columns, double* c, std::ptrdiff_t ldc, bool accumulate) = nullptr;
    void (*axpy_columns)(std::size_t m, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t csa,
                         const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb, double* c,
                         std::ptrdiff_t ldc, bool accumulate) = nullptr;
};

struct TuneEntry {
    int mr = 0;
    int nr = 0;
    int kc = 0;
    int mc = 0;
    int nc = 0;
    double rate = 0.0;
};

struct TuneData {
    bool valid = false;
    Isa isa = Isa::Portable;
    std::vector<TuneEntry> entries;
    std::string path;
};

std::string cpu_signature();
std::string default_tuning_path();
TuneData load_tuning();
bool save_tuning(const TuneData& data, const std::string& path, std::string& error);

bool prepare_kernel(Isa isa, int variant, Kernel& out);
double measure_packed(const Kernel& kernel, std::size_t m, std::size_t n, std::size_t k, int repeats);

bool cpu_supports(Isa isa);
int kernel_variant_count(Isa isa);
bool kernel_variant_shape(Isa isa, int variant, int& mr, int& nr);
bool generate_kernel(Isa isa, int variant, Kernel& out);
VecOps vec_ops(Isa isa);

}
}
