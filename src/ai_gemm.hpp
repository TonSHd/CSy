#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>

namespace csy {
namespace aik {

enum class Isa { Portable, Avx2, Avx512 };
enum class Act { Linear, Relu, Sigmoid, Tanh };

struct Epilogue {
    const double* bias = nullptr;
    Act act = Act::Linear;
    double* sgd_param = nullptr;
    double sgd_rate = 0.0;

    bool active() const { return bias || act != Act::Linear || sgd_param; }
};

Isa active_isa();
const char* isa_name(Isa isa);

void gemm(std::size_t m, std::size_t n, std::size_t k,
          const double* a, std::ptrdiff_t rsa, std::ptrdiff_t csa,
          const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
          double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads);

void gemm(std::size_t m, std::size_t n, std::size_t k,
          const double* a, std::ptrdiff_t rsa, std::ptrdiff_t csa,
          const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb,
          double* c, std::ptrdiff_t ldc, bool accumulate, unsigned threads,
          const Epilogue& epilogue);

unsigned usable_threads(unsigned requested, double work);
unsigned default_thread_count();

bool autotune(std::ostream& log, const std::string& path, bool quick);
std::string kernel_summary();

void activate(Act kind, double* values, std::size_t count);
double dot(const double* a, const double* b, std::size_t count);

}
}
