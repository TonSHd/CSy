#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace csy {
namespace aig {

// Reduced-precision number formats for mixed-precision training on the CPU backend. Values are
// stored as doubles that hold exactly the numbers the format can represent.
enum class Precision { F64, BF16, FP16 };

struct PrecisionOptions {
    double loss_scale = 0.0;          // 0 picks the default: 65536 for fp16, 1 for bf16
    int dynamic = -1;                 // -1 picks the default: on for fp16, off for bf16
    std::size_t growth_interval = 2000;
};

struct PrecisionInfo {
    Precision format = Precision::F64;
    double loss_scale = 1.0;
    bool dynamic = false;
    std::size_t overflow_retries = 0;
    std::size_t skipped_steps = 0;
    std::size_t good_steps = 0;
};

constexpr double kFp16Max = 65504.0;
constexpr double kFp16MinNormal = 6.103515625e-05;       // 2^-14
constexpr double kBf16Max = 3.3895313892515355e38;       // (2 - 2^-7) * 2^127
constexpr double kBf16MinNormal = 1.1754943508222875e-38; // 2^-126

// Round to nearest, ties to even, with the format's overflow to infinity and subnormal range.
inline double round_to_grid(double x, int mantissa_bits, double min_normal, int subnormal_exponent, double max_finite) {
    if (!std::isfinite(x)) return x;
    const double a = std::fabs(x);
    if (a == 0.0) return x;
    double r;
    if (a < min_normal) {
        const double quantum = std::ldexp(1.0, subnormal_exponent);
        r = std::nearbyint(a / quantum) * quantum;
    } else {
        int e = 0;
        std::frexp(a, &e);
        const double quantum = std::ldexp(1.0, e - 1 - mantissa_bits);
        r = std::nearbyint(a / quantum) * quantum;
    }
    if (r > max_finite) r = std::numeric_limits<double>::infinity();
    return std::copysign(r, x);
}

inline double round_fp16(double x) { return round_to_grid(x, 10, kFp16MinNormal, -24, kFp16Max); }
inline double round_bf16(double x) { return round_to_grid(x, 7, kBf16MinNormal, -133, kBf16Max); }

inline double round_value(Precision p, double x) {
    switch (p) {
        case Precision::BF16: return round_bf16(x);
        case Precision::FP16: return round_fp16(x);
        case Precision::F64: return x;
    }
    return x;
}

inline void round_buffer(double* data, std::size_t count, Precision p) {
    if (p == Precision::F64) return;
    if (p == Precision::BF16) {
        for (std::size_t i = 0; i < count; ++i) data[i] = round_bf16(data[i]);
    } else {
        for (std::size_t i = 0; i < count; ++i) data[i] = round_fp16(data[i]);
    }
}

}
}
