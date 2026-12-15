#pragma once

#include "emu.hpp"

typedef int cublasStatus_t;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
enum cublasOperation_t { CUBLAS_OP_N, CUBLAS_OP_T };
struct cublasContext {};
typedef cublasContext* cublasHandle_t;

inline cublasStatus_t cublasCreate(cublasHandle_t* handle) { *handle = new cublasContext(); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t handle) { delete handle; return CUBLAS_STATUS_SUCCESS; }

inline cublasStatus_t cublasSgemm(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                  const float* alpha, const float* a, int lda, const float* b, int ldb,
                                  const float* beta, float* c, int ldc) {
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double sum = 0.0;
            for (int p = 0; p < k; ++p) {
                const float av = ta == CUBLAS_OP_N ? a[i + static_cast<std::size_t>(p) * lda] : a[p + static_cast<std::size_t>(i) * lda];
                const float bv = tb == CUBLAS_OP_N ? b[p + static_cast<std::size_t>(j) * ldb] : b[j + static_cast<std::size_t>(p) * ldb];
                sum += static_cast<double>(av) * bv;
            }
            float& out = c[i + static_cast<std::size_t>(j) * ldc];
            out = static_cast<float>(*alpha * sum + (*beta == 0.0f ? 0.0 : static_cast<double>(*beta) * out));
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}
