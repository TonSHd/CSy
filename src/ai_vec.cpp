#include "ai_gemm_internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) && defined(__linux__)
#include <immintrin.h>
#define CSY_AI_X86 1
#define CSY_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define CSY_TARGET_AVX512 __attribute__((target("avx512f,avx2,fma")))
#endif

namespace csy {
namespace aik {

namespace {

constexpr double inv_fact(int k) {
    double f = 1.0;
    for (int i = 2; i <= k; ++i) f *= static_cast<double>(i);
    return 1.0 / f;
}

constexpr double kLog2e = 1.4426950408889634074;
constexpr double kLn2Hi = 0.693147180559945286226764;
constexpr double kLn2Lo = 2.319046813846299558e-17;
constexpr double kPoly[] = {
    inv_fact(13), inv_fact(12), inv_fact(11), inv_fact(10), inv_fact(9), inv_fact(8),
    inv_fact(7), inv_fact(6), inv_fact(5), inv_fact(4), inv_fact(3), inv_fact(2)};
constexpr int kPolyCount = 12;
constexpr double kTanhSaturation = 20.0;
constexpr double kTanhClamp = 40.0;
constexpr double kExpHigh = 710.0;
constexpr double kExpLow = -746.0;

void sigmoid_portable(double* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) p[i] = 1.0 / (1.0 + std::exp(-p[i]));
}

void tanh_portable(double* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) p[i] = std::tanh(p[i]);
}

double dot_portable(const double* a, const double* b, std::size_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

void dot_rows_portable(std::size_t rows, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t lda,
                       const double* const* columns, double* c, std::ptrdiff_t ldc, bool accumulate) {
    for (std::size_t i = 0; i < rows; ++i) {
        const double* row = a + static_cast<std::ptrdiff_t>(i) * lda;
        for (std::size_t j = 0; j < n; ++j) {
            const double v = dot_portable(row, columns[j], k);
            double& slot = c[static_cast<std::ptrdiff_t>(i) * ldc + static_cast<std::ptrdiff_t>(j)];
            slot = accumulate ? slot + v : v;
        }
    }
}

void axpy_columns_portable(std::size_t m, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t csa,
                           const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb, double* c,
                           std::ptrdiff_t ldc, bool accumulate) {
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < m; ++i) {
            double sum = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                sum += a[static_cast<std::ptrdiff_t>(i) + static_cast<std::ptrdiff_t>(p) * csa] *
                       b[static_cast<std::ptrdiff_t>(p) * rsb + static_cast<std::ptrdiff_t>(j) * csb];
            }
            double& slot = c[static_cast<std::ptrdiff_t>(i) * ldc + static_cast<std::ptrdiff_t>(j)];
            slot = accumulate ? slot + sum : sum;
        }
    }
}

#ifdef CSY_AI_X86

CSY_TARGET_AVX2 inline __m256d poly_avx2(__m256d r) {
    __m256d p = _mm256_set1_pd(kPoly[0]);
    for (int i = 1; i < kPolyCount; ++i) p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(kPoly[i]));
    return _mm256_fmadd_pd(p, _mm256_mul_pd(r, r), r);
}

CSY_TARGET_AVX2 inline __m256d reduce_avx2(__m256d value, __m256d nd) {
    __m256d r = _mm256_fnmadd_pd(nd, _mm256_set1_pd(kLn2Hi), value);
    return _mm256_fnmadd_pd(nd, _mm256_set1_pd(kLn2Lo), r);
}

CSY_TARGET_AVX2 inline __m256d pow2_avx2(__m128i n) {
    const __m256i bits = _mm256_slli_epi64(
        _mm256_add_epi64(_mm256_cvtepi32_epi64(n), _mm256_set1_epi64x(1023)), 52);
    return _mm256_castsi256_pd(bits);
}

CSY_TARGET_AVX2 inline __m256d exp_avx2(__m256d t) {
    t = _mm256_min_pd(_mm256_set1_pd(kExpHigh), t);
    t = _mm256_max_pd(_mm256_set1_pd(kExpLow), t);
    const __m256d nd = _mm256_round_pd(_mm256_mul_pd(t, _mm256_set1_pd(kLog2e)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = reduce_avx2(t, nd);
    const __m256d e = _mm256_add_pd(_mm256_set1_pd(1.0), poly_avx2(r));
    const __m128i ni = _mm256_cvtpd_epi32(nd);
    const __m128i n1 = _mm_srai_epi32(ni, 1);
    const __m128i n2 = _mm_sub_epi32(ni, n1);
    return _mm256_mul_pd(_mm256_mul_pd(e, pow2_avx2(n1)), pow2_avx2(n2));
}

CSY_TARGET_AVX2 inline __m256d sigmoid_lane_avx2(__m256d x) {
    const __m256d negated = _mm256_xor_pd(x, _mm256_set1_pd(-0.0));
    const __m256d e = exp_avx2(negated);
    return _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_add_pd(_mm256_set1_pd(1.0), e));
}

CSY_TARGET_AVX2 inline __m256d tanh_lane_avx2(__m256d x) {
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(sign_mask, x);
    const __m256d saturated = _mm256_cmp_pd(ax, _mm256_set1_pd(kTanhSaturation), _CMP_GE_OQ);
    const __m256d y = _mm256_min_pd(_mm256_set1_pd(kTanhClamp), _mm256_add_pd(ax, ax));
    const __m256d nd = _mm256_round_pd(_mm256_mul_pd(y, _mm256_set1_pd(kLog2e)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d q = poly_avx2(reduce_avx2(y, nd));
    const __m256d s = pow2_avx2(_mm256_cvtpd_epi32(nd));
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d em1 = _mm256_fmadd_pd(s, q, _mm256_sub_pd(s, one));
    __m256d result = _mm256_div_pd(em1, _mm256_add_pd(em1, _mm256_set1_pd(2.0)));
    result = _mm256_blendv_pd(result, one, saturated);
    return _mm256_or_pd(result, _mm256_and_pd(x, sign_mask));
}

CSY_TARGET_AVX2 void sigmoid_avx2(double* p, std::size_t n) {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(p + i, sigmoid_lane_avx2(_mm256_loadu_pd(p + i)));
    if (i < n) {
        alignas(32) double tmp[4] = {0.0, 0.0, 0.0, 0.0};
        std::memcpy(tmp, p + i, (n - i) * sizeof(double));
        _mm256_store_pd(tmp, sigmoid_lane_avx2(_mm256_load_pd(tmp)));
        std::memcpy(p + i, tmp, (n - i) * sizeof(double));
    }
}

CSY_TARGET_AVX2 void tanh_avx2(double* p, std::size_t n) {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(p + i, tanh_lane_avx2(_mm256_loadu_pd(p + i)));
    if (i < n) {
        alignas(32) double tmp[4] = {0.0, 0.0, 0.0, 0.0};
        std::memcpy(tmp, p + i, (n - i) * sizeof(double));
        _mm256_store_pd(tmp, tanh_lane_avx2(_mm256_load_pd(tmp)));
        std::memcpy(p + i, tmp, (n - i) * sizeof(double));
    }
}

CSY_TARGET_AVX2 double dot_avx2(const double* a, const double* b, std::size_t n) {
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12), s3);
    }
    for (; i + 4 <= n; i += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    const __m256d sum = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, sum);
    double s = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

CSY_TARGET_AVX2 void dot_rows_avx2(std::size_t rows, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t lda,
                                   const double* const* columns, double* c, std::ptrdiff_t ldc, bool accumulate) {
    for (std::size_t i = 0; i < rows; ++i) {
        const double* row = a + static_cast<std::ptrdiff_t>(i) * lda;
        for (std::size_t j = 0; j < n; ++j) {
            const double v = dot_avx2(row, columns[j], k);
            double& slot = c[static_cast<std::ptrdiff_t>(i) * ldc + static_cast<std::ptrdiff_t>(j)];
            slot = accumulate ? slot + v : v;
        }
    }
}

CSY_TARGET_AVX2 void axpy_columns_avx2(std::size_t m, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t csa,
                                       const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb, double* c,
                                       std::ptrdiff_t ldc, bool accumulate) {
    for (std::size_t j = 0; j < n; ++j) {
        const double* bcol = b + static_cast<std::ptrdiff_t>(j) * csb;
        std::size_t i = 0;
        for (; i + 16 <= m; i += 16) {
            __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
            const double* ap = a + i;
            const double* bp = bcol;
            for (std::size_t p = 0; p < k; ++p, ap += csa, bp += rsb) {
                const __m256d bv = _mm256_set1_pd(*bp);
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap), bv, s0);
                s1 = _mm256_fmadd_pd(_mm256_loadu_pd(ap + 4), bv, s1);
                s2 = _mm256_fmadd_pd(_mm256_loadu_pd(ap + 8), bv, s2);
                s3 = _mm256_fmadd_pd(_mm256_loadu_pd(ap + 12), bv, s3);
            }
            alignas(32) double t[16];
            _mm256_store_pd(t, s0);
            _mm256_store_pd(t + 4, s1);
            _mm256_store_pd(t + 8, s2);
            _mm256_store_pd(t + 12, s3);
            for (int r = 0; r < 16; ++r) {
                double& slot = c[static_cast<std::ptrdiff_t>(i + r) * ldc + static_cast<std::ptrdiff_t>(j)];
                slot = accumulate ? slot + t[r] : t[r];
            }
        }
        for (; i + 4 <= m; i += 4) {
            __m256d s0 = _mm256_setzero_pd();
            const double* ap = a + i;
            const double* bp = bcol;
            for (std::size_t p = 0; p < k; ++p, ap += csa, bp += rsb) {
                s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap), _mm256_set1_pd(*bp), s0);
            }
            alignas(32) double t[4];
            _mm256_store_pd(t, s0);
            for (int r = 0; r < 4; ++r) {
                double& slot = c[static_cast<std::ptrdiff_t>(i + r) * ldc + static_cast<std::ptrdiff_t>(j)];
                slot = accumulate ? slot + t[r] : t[r];
            }
        }
        for (; i < m; ++i) {
            double sum = 0.0;
            const double* ap = a + i;
            const double* bp = bcol;
            for (std::size_t p = 0; p < k; ++p, ap += csa, bp += rsb) sum += (*ap) * (*bp);
            double& slot = c[static_cast<std::ptrdiff_t>(i) * ldc + static_cast<std::ptrdiff_t>(j)];
            slot = accumulate ? slot + sum : sum;
        }
    }
}

CSY_TARGET_AVX512 inline __m512d poly_avx512(__m512d r) {
    __m512d p = _mm512_set1_pd(kPoly[0]);
    for (int i = 1; i < kPolyCount; ++i) p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kPoly[i]));
    return _mm512_fmadd_pd(p, _mm512_mul_pd(r, r), r);
}

CSY_TARGET_AVX512 inline __m512d reduce_avx512(__m512d value, __m512d nd) {
    __m512d r = _mm512_fnmadd_pd(nd, _mm512_set1_pd(kLn2Hi), value);
    return _mm512_fnmadd_pd(nd, _mm512_set1_pd(kLn2Lo), r);
}

CSY_TARGET_AVX512 inline __m512d exp_avx512(__m512d t) {
    t = _mm512_min_pd(_mm512_set1_pd(kExpHigh), t);
    t = _mm512_max_pd(_mm512_set1_pd(kExpLow), t);
    const __m512d nd = _mm512_roundscale_pd(_mm512_mul_pd(t, _mm512_set1_pd(kLog2e)),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d e = _mm512_add_pd(_mm512_set1_pd(1.0), poly_avx512(reduce_avx512(t, nd)));
    return _mm512_scalef_pd(e, nd);
}

CSY_TARGET_AVX512 inline __m512d sigmoid_lane_avx512(__m512d x) {
    const __m512i flipped = _mm512_xor_si512(_mm512_castpd_si512(x),
                                             _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL)));
    const __m512d e = exp_avx512(_mm512_castsi512_pd(flipped));
    return _mm512_div_pd(_mm512_set1_pd(1.0), _mm512_add_pd(_mm512_set1_pd(1.0), e));
}

CSY_TARGET_AVX512 inline __m512d tanh_lane_avx512(__m512d x) {
    const __m512i sign_bits = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL));
    const __m512i xi = _mm512_castpd_si512(x);
    const __m512d ax = _mm512_castsi512_pd(_mm512_andnot_si512(sign_bits, xi));
    const __mmask8 saturated = _mm512_cmp_pd_mask(ax, _mm512_set1_pd(kTanhSaturation), _CMP_GE_OQ);
    const __m512d y = _mm512_min_pd(_mm512_set1_pd(kTanhClamp), _mm512_add_pd(ax, ax));
    const __m512d nd = _mm512_roundscale_pd(_mm512_mul_pd(y, _mm512_set1_pd(kLog2e)),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d q = poly_avx512(reduce_avx512(y, nd));
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d s = _mm512_scalef_pd(one, nd);
    const __m512d em1 = _mm512_fmadd_pd(s, q, _mm512_sub_pd(s, one));
    __m512d result = _mm512_div_pd(em1, _mm512_add_pd(em1, _mm512_set1_pd(2.0)));
    result = _mm512_mask_blend_pd(saturated, result, one);
    const __m512i signed_result = _mm512_or_si512(_mm512_castpd_si512(result),
                                                  _mm512_and_si512(xi, sign_bits));
    return _mm512_castsi512_pd(signed_result);
}

CSY_TARGET_AVX512 void sigmoid_avx512(double* p, std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm512_storeu_pd(p + i, sigmoid_lane_avx512(_mm512_loadu_pd(p + i)));
    if (i < n) {
        const __mmask8 mask = static_cast<__mmask8>((1u << (n - i)) - 1u);
        _mm512_mask_storeu_pd(p + i, mask, sigmoid_lane_avx512(_mm512_maskz_loadu_pd(mask, p + i)));
    }
}

CSY_TARGET_AVX512 void tanh_avx512(double* p, std::size_t n) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm512_storeu_pd(p + i, tanh_lane_avx512(_mm512_loadu_pd(p + i)));
    if (i < n) {
        const __mmask8 mask = static_cast<__mmask8>((1u << (n - i)) - 1u);
        _mm512_mask_storeu_pd(p + i, mask, tanh_lane_avx512(_mm512_maskz_loadu_pd(mask, p + i)));
    }
}

CSY_TARGET_AVX512 double dot_avx512(const double* a, const double* b, std::size_t n) {
    __m512d s0 = _mm512_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), s0);
        s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8), _mm512_loadu_pd(b + i + 8), s1);
        s2 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 16), _mm512_loadu_pd(b + i + 16), s2);
        s3 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 24), _mm512_loadu_pd(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), s0);
    const __m512d sum = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
    alignas(64) double lanes[8];
    _mm512_store_pd(lanes, sum);
    double s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

CSY_TARGET_AVX512 void dot_rows_avx512(std::size_t rows, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t lda,
                                       const double* const* columns, double* c, std::ptrdiff_t ldc, bool accumulate) {
    for (std::size_t i = 0; i < rows; ++i) {
        const double* row = a + static_cast<std::ptrdiff_t>(i) * lda;
        for (std::size_t j = 0; j < n; ++j) {
            const double v = dot_avx512(row, columns[j], k);
            double& slot = c[static_cast<std::ptrdiff_t>(i) * ldc + static_cast<std::ptrdiff_t>(j)];
            slot = accumulate ? slot + v : v;
        }
    }
}

CSY_TARGET_AVX512 void axpy_columns_avx512(std::size_t m, std::size_t n, std::size_t k, const double* a, std::ptrdiff_t csa,
                                           const double* b, std::ptrdiff_t rsb, std::ptrdiff_t csb, double* c,
                                           std::ptrdiff_t ldc, bool accumulate) {
    for (std::size_t j = 0; j < n; ++j) {
        const double* bcol = b + static_cast<std::ptrdiff_t>(j) * csb;
        std::size_t i = 0;
        for (; i + 32 <= m; i += 32) {
            __m512d s0 = _mm512_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
            const double* ap = a + i;
            const double* bp = bcol;
            for (std::size_t p = 0; p < k; ++p, ap += csa, bp += rsb) {
                const __m512d bv = _mm512_set1_pd(*bp);
                s0 = _mm512_fmadd_pd(_mm512_loadu_pd(ap), bv, s0);
                s1 = _mm512_fmadd_pd(_mm512_loadu_pd(ap + 8), bv, s1);
                s2 = _mm512_fmadd_pd(_mm512_loadu_pd(ap + 16), bv, s2);
                s3 = _mm512_fmadd_pd(_mm512_loadu_pd(ap + 24), bv, s3);
            }
            alignas(64) double t[32];
            _mm512_store_pd(t, s0);
            _mm512_store_pd(t + 8, s1);
            _mm512_store_pd(t + 16, s2);
            _mm512_store_pd(t + 24, s3);
            for (int r = 0; r < 32; ++r) {
                double& slot = c[static_cast<std::ptrdiff_t>(i + r) * ldc + static_cast<std::ptrdiff_t>(j)];
                slot = accumulate ? slot + t[r] : t[r];
            }
        }
        for (; i < m; i += 8) {
            const std::size_t left = std::min<std::size_t>(8, m - i);
            const __mmask8 mask = static_cast<__mmask8>((1u << left) - 1u);
            __m512d s0 = _mm512_setzero_pd();
            const double* ap = a + i;
            const double* bp = bcol;
            for (std::size_t p = 0; p < k; ++p, ap += csa, bp += rsb) {
                s0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, ap), _mm512_set1_pd(*bp), s0);
            }
            alignas(64) double t[8];
            _mm512_store_pd(t, s0);
            for (std::size_t r = 0; r < left; ++r) {
                double& slot = c[static_cast<std::ptrdiff_t>(i + r) * ldc + static_cast<std::ptrdiff_t>(j)];
                slot = accumulate ? slot + t[r] : t[r];
            }
        }
    }
}

#endif

}

VecOps vec_ops(Isa isa) {
    VecOps ops;
    ops.sigmoid = sigmoid_portable;
    ops.tanh_fn = tanh_portable;
    ops.dot = dot_portable;
    ops.dot_rows = dot_rows_portable;
    ops.axpy_columns = axpy_columns_portable;
#ifdef CSY_AI_X86
    if (isa == Isa::Avx2) {
        ops.sigmoid = sigmoid_avx2;
        ops.tanh_fn = tanh_avx2;
        ops.dot = dot_avx2;
        ops.dot_rows = dot_rows_avx2;
        ops.axpy_columns = axpy_columns_avx2;
    } else if (isa == Isa::Avx512) {
        ops.sigmoid = sigmoid_avx512;
        ops.tanh_fn = tanh_avx512;
        ops.dot = dot_avx512;
        ops.dot_rows = dot_rows_avx512;
        ops.axpy_columns = axpy_columns_avx512;
    }
#endif
    return ops;
}

}
}
