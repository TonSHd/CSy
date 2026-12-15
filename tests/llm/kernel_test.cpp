#include "llm_gpu.hpp"
#include "llm_quant.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

using namespace csy::llm;

static int failures = 0;

static void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

static std::vector<unsigned short> make_bf16(std::size_t n, std::mt19937& rng, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<unsigned short> v(n);
    for (auto& x : v) x = float_to_bf16(d(rng));
    return v;
}

static void test_half_round_trip() {
    bool ok = true;
    for (unsigned h = 0; h < 65536; ++h) {
        if ((h & 0x7C00u) == 0x7C00u) continue;
        const float f = f16_to_float(static_cast<unsigned short>(h));
        if (float_to_f16(f) != h) {
            ok = false;
            std::printf("half %04x -> %g -> %04x\n", h, f, float_to_f16(f));
            break;
        }
    }
    expect(ok, "float16 round trip over every finite value");
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-60000.0f, 60000.0f);
    bool close = true;
    for (int i = 0; i < 200000; ++i) {
        const float x = d(rng) * std::pow(2.0f, static_cast<float>(static_cast<int>(rng() % 40) - 30));
        if (std::fabs(x) > 65000.0f) continue;
        const float back = f16_to_float(float_to_f16(x));
        const float tol = std::max(std::fabs(x) * 0.000489f, 6.0e-8f);
        if (std::fabs(back - x) > tol) {
            close = false;
            std::printf("float16 rounding off for %g -> %g\n", x, back);
            break;
        }
    }
    expect(close, "float16 conversion stays within half a unit of precision");
}

static void test_gemv(WeightFormat format, const char* label, std::size_t cols) {
    auto backend = make_emulated_backend();
    std::mt19937 rng(7);
    const std::size_t rows = 21;
    std::vector<unsigned short> w = make_bf16(rows * cols, rng, 0.3f);
    Matrix m;
    m.data = reinterpret_cast<const unsigned char*>(w.data());
    m.dtype = DType::BF16;
    m.rows = rows;
    m.cols = cols;

    std::vector<unsigned char> data(packed_data_bytes(format, rows, cols));
    std::vector<unsigned short> scales(packed_scale_count(format, rows, cols));
    std::vector<unsigned short> mins(format == WeightFormat::Q4 ? scales.size() : 0);
    pack_rows(m, 0, rows, format, data.data(), scales.empty() ? nullptr : scales.data(), mins.empty() ? nullptr : mins.data(), 1);

    std::vector<float> x(cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);

    std::vector<float> exact(rows, 0.0f);
    std::vector<float> packed_ref(rows, 0.0f);
    std::vector<float> row(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        row_to_floats(m, r, row.data());
        for (std::size_t c = 0; c < cols; ++c) exact[r] += row[c] * x[c];
        for (std::size_t c = 0; c < cols; ++c) {
            float value;
            const std::size_t g = r * (cols / kQuantGroup) + c / kQuantGroup;
            if (format == WeightFormat::BF16) {
                value = row[c];
            } else if (format == WeightFormat::Q8) {
                value = static_cast<float>(static_cast<signed char>(data[r * cols + c])) * f16_to_float(scales[g]);
            } else {
                const unsigned byte = data[r * (cols / 2) + c / 2];
                const unsigned nib = (c & 1) ? (byte >> 4) : (byte & 15u);
                value = static_cast<float>(nib) * f16_to_float(scales[g]) + f16_to_float(mins[g]);
            }
            packed_ref[r] += value * x[c];
        }
    }

    void* d_data = backend->allocate(data.size());
    void* d_scales = backend->allocate(std::max<std::size_t>(scales.size() * 2, 16));
    void* d_mins = backend->allocate(std::max<std::size_t>(mins.size() * 2, 16));
    float* d_x = static_cast<float*>(backend->allocate(cols * sizeof(float)));
    float* d_y = static_cast<float*>(backend->allocate(rows * sizeof(float)));
    backend->upload(d_data, data.data(), data.size());
    if (!scales.empty()) backend->upload(d_scales, scales.data(), scales.size() * 2);
    if (!mins.empty()) backend->upload(d_mins, mins.data(), mins.size() * 2);
    backend->upload(d_x, x.data(), cols * sizeof(float));
    backend->clear(d_y, rows * sizeof(float));
    const KernelId id = format == WeightFormat::BF16 ? KernelId::GemvBf16
                        : format == WeightFormat::Q8 ? KernelId::GemvQ8
                                                     : KernelId::GemvQ4;
    backend->launch(id, static_cast<unsigned>(rows), 32, gemv_shared_bytes(static_cast<int>(format), cols),
                    {KernelArg::pointer(d_data), KernelArg::pointer(d_scales), KernelArg::pointer(d_mins),
                     KernelArg::pointer(d_x), KernelArg::pointer(nullptr), KernelArg::pointer(d_y),
                     KernelArg::integer(static_cast<int>(rows)), KernelArg::integer(static_cast<int>(cols)),
                     KernelArg::integer(0)});
    std::vector<float> got(rows);
    backend->download(got.data(), d_y, rows * sizeof(float));

    double kernel_vs_packed = 0;
    double packed_vs_exact = 0;
    double exact_scale = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        kernel_vs_packed = std::max(kernel_vs_packed, static_cast<double>(std::fabs(got[r] - packed_ref[r])));
        packed_vs_exact = std::max(packed_vs_exact, static_cast<double>(std::fabs(packed_ref[r] - exact[r])));
        exact_scale = std::max(exact_scale, static_cast<double>(std::fabs(exact[r])));
    }
    std::printf("%s: kernel vs packed %.2e, packed vs exact %.3f (output scale %.2f)\n", label, kernel_vs_packed, packed_vs_exact, exact_scale);
    expect(kernel_vs_packed < 5e-6 * std::max(exact_scale, 1.0), (std::string(label) + " kernel equals the dequantized product").c_str());
    const double limit = std::max(exact_scale, 1.0) * (format == WeightFormat::BF16 ? 1e-5 : (format == WeightFormat::Q8 ? 0.02 : 0.12));
    expect(packed_vs_exact < limit, (std::string(label) + " quantization error is small").c_str());
}


static void test_gemm(WeightFormat format, const char* label, std::size_t cols, std::size_t nb, bool use_x2) {
    auto backend = make_emulated_backend();
    std::mt19937 rng(11);
    const std::size_t rows = 19;
    std::vector<unsigned short> w = make_bf16(rows * cols, rng, 0.3f);
    Matrix m;
    m.data = reinterpret_cast<const unsigned char*>(w.data());
    m.dtype = DType::BF16;
    m.rows = rows;
    m.cols = cols;
    std::vector<unsigned char> data(packed_data_bytes(format, rows, cols));
    std::vector<unsigned short> scales(packed_scale_count(format, rows, cols));
    std::vector<unsigned short> mins(format == WeightFormat::Q4 ? scales.size() : 0);
    pack_rows(m, 0, rows, format, data.data(), scales.empty() ? nullptr : scales.data(), mins.empty() ? nullptr : mins.data(), 1);

    const std::size_t x_stride = cols + 8;
    std::vector<float> x(nb * x_stride, 0.0f);
    std::vector<float> x2(nb * x_stride, 0.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (std::size_t b = 0; b < nb; ++b) {
        for (std::size_t c = 0; c < cols; ++c) {
            x[b * x_stride + c] = nd(rng);
            x2[b * x_stride + c] = nd(rng);
        }
    }
    std::vector<float> ref(nb * rows, 0.0f);
    std::vector<float> row(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            float value;
            const std::size_t g = r * (cols / kQuantGroup) + c / kQuantGroup;
            if (format == WeightFormat::BF16) {
                row_to_floats(m, r, row.data());
                value = row[c];
            } else if (format == WeightFormat::Q8) {
                value = static_cast<float>(static_cast<signed char>(data[r * cols + c])) * f16_to_float(scales[g]);
            } else {
                const unsigned byte = data[r * (cols / 2) + c / 2];
                const unsigned nib = (c & 1) ? (byte >> 4) : (byte & 15u);
                value = static_cast<float>(nib) * f16_to_float(scales[g]) + f16_to_float(mins[g]);
            }
            for (std::size_t b = 0; b < nb; ++b) {
                float xv = x[b * x_stride + c];
                if (use_x2) xv = xv / (1.0f + std::exp(-xv)) * x2[b * x_stride + c];
                ref[b * rows + r] += value * xv;
            }
        }
    }
    void* d_data = backend->allocate(data.size());
    void* d_scales = backend->allocate(std::max<std::size_t>(scales.size() * 2, 16));
    void* d_mins = backend->allocate(std::max<std::size_t>(mins.size() * 2, 16));
    float* d_x = static_cast<float*>(backend->allocate(x.size() * sizeof(float)));
    float* d_x2 = static_cast<float*>(backend->allocate(x2.size() * sizeof(float)));
    float* d_y = static_cast<float*>(backend->allocate(nb * rows * sizeof(float)));
    backend->upload(d_data, data.data(), data.size());
    if (!scales.empty()) backend->upload(d_scales, scales.data(), scales.size() * 2);
    if (!mins.empty()) backend->upload(d_mins, mins.data(), mins.size() * 2);
    backend->upload(d_x, x.data(), x.size() * sizeof(float));
    backend->upload(d_x2, x2.data(), x2.size() * sizeof(float));
    backend->clear(d_y, nb * rows * sizeof(float));
    const KernelId id = format == WeightFormat::BF16 ? KernelId::GemmBf16
                        : format == WeightFormat::Q8 ? KernelId::GemmQ8
                                                     : KernelId::GemmQ4;
    const bool tensor = format != WeightFormat::BF16;
    const unsigned grid = tensor ? static_cast<unsigned>((rows + 15) / 16) : static_cast<unsigned>(rows);
    const std::size_t shared = tensor ? 16 * (format == WeightFormat::Q8 ? 140 : 84) + 16 * 136 * 2 : nb * 544 * sizeof(float);
    backend->launch(id, grid, 32, shared,
                    {KernelArg::pointer(d_data), KernelArg::pointer(d_scales), KernelArg::pointer(d_mins),
                     KernelArg::pointer(d_x), KernelArg::pointer(use_x2 ? d_x2 : nullptr), KernelArg::pointer(d_y),
                     KernelArg::integer(static_cast<int>(rows)), KernelArg::integer(static_cast<int>(cols)),
                     KernelArg::integer(0), KernelArg::integer(static_cast<int>(nb)),
                     KernelArg::integer(static_cast<int>(x_stride)), KernelArg::integer(static_cast<int>(rows))});
    std::vector<float> got(nb * rows);
    backend->download(got.data(), d_y, got.size() * sizeof(float));
    double worst = 0;
    double scale = 1;
    for (std::size_t i = 0; i < got.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::fabs(got[i] - ref[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(ref[i])));
    }
    char name[160];
    std::snprintf(name, sizeof(name), "%s batched product, %zu columns, %zu vectors%s (diff %.1e)", label, cols, nb,
                  use_x2 ? ", fused gate" : "", worst);
    expect(worst < (format == WeightFormat::BF16 ? 5e-6 : 2.5e-3) * scale, name);
}

int main() {
    test_half_round_trip();
    for (std::size_t cols : {96, 2560, 4128}) {
        test_gemv(WeightFormat::BF16, ("bf16 " + std::to_string(cols)).c_str(), cols);
        test_gemv(WeightFormat::Q8, ("q8 " + std::to_string(cols)).c_str(), cols);
        test_gemv(WeightFormat::Q4, ("q4 " + std::to_string(cols)).c_str(), cols);
    }
    for (std::size_t cols : {96, 544, 2560}) {
        for (std::size_t nb : {1, 3, 16}) {
            test_gemm(WeightFormat::BF16, "bf16", cols, nb, nb == 3);
            test_gemm(WeightFormat::Q8, "q8", cols, nb, nb == 3);
            test_gemm(WeightFormat::Q4, "q4", cols, nb, nb == 3);
        }
    }
    std::printf(failures ? "FAILED\n" : "PASSED\n");
    return failures ? 1 : 0;
}
