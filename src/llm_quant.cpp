#include "llm_quant.hpp"
#include "ai_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace csy {
namespace llm {

std::size_t packed_data_bytes(WeightFormat format, std::size_t rows, std::size_t cols) {
    switch (format) {
        case WeightFormat::BF16: return rows * cols * 2;
        case WeightFormat::Q8: return rows * cols;
        case WeightFormat::Q4: return rows * cols / 2;
    }
    return 0;
}

std::size_t packed_scale_count(WeightFormat format, std::size_t rows, std::size_t cols) {
    return format == WeightFormat::BF16 ? 0 : rows * (cols / kQuantGroup);
}

unsigned short float_to_f16(float v) {
    std::uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t abs_bits = x & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F800000u) {
        return static_cast<unsigned short>(sign | 0x7C00u | (abs_bits > 0x7F800000u ? 0x200u : 0u));
    }
    if (abs_bits >= 0x477FF000u) return static_cast<unsigned short>(sign | 0x7BFFu);
    if (abs_bits < 0x33000001u) return static_cast<unsigned short>(sign);
    if (abs_bits < 0x38800000u) {
        const std::uint32_t mant = (abs_bits & 0x7FFFFFu) | 0x800000u;
        const int shift = 126 - static_cast<int>(abs_bits >> 23);
        std::uint32_t half = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<unsigned short>(sign | half);
    }
    std::uint32_t half = ((abs_bits - 0x38000000u) >> 13);
    const std::uint32_t rem = abs_bits & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<unsigned short>(sign | half);
}

unsigned short float_to_bf16(float v) {
    std::uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<unsigned short>((x >> 16) | 0x40u);
    const std::uint32_t rounded = x + 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<unsigned short>(rounded >> 16);
}

void row_to_floats(const Matrix& m, std::size_t row, float* out) {
    const std::size_t width = m.dtype == DType::F32 ? 4 : 2;
    const unsigned char* p = m.data + row * m.cols * width;
    for (std::size_t i = 0; i < m.cols; ++i) {
        if (m.dtype == DType::F32) {
            float v;
            std::memcpy(&v, p + i * 4, 4);
            out[i] = v;
        } else {
            unsigned short bits;
            std::memcpy(&bits, p + i * 2, 2);
            out[i] = m.dtype == DType::BF16 ? bf16_to_float(bits) : f16_to_float(bits);
        }
    }
}

namespace {

void pack_one_row(const Matrix& m, std::size_t row, WeightFormat format, unsigned char* data, unsigned short* scales,
                  unsigned short* mins, std::vector<float>& buffer) {
    const std::size_t cols = m.cols;
    float* w = buffer.data();
    if (format == WeightFormat::BF16 && m.dtype == DType::BF16) {
        std::memcpy(data, m.data + row * cols * 2, cols * 2);
        return;
    }
    row_to_floats(m, row, w);
    if (format == WeightFormat::BF16) {
        unsigned short* dst = reinterpret_cast<unsigned short*>(data);
        for (std::size_t i = 0; i < cols; ++i) dst[i] = float_to_bf16(w[i]);
        return;
    }
    const std::size_t groups = cols / kQuantGroup;
    for (std::size_t g = 0; g < groups; ++g) {
        const float* gw = w + g * kQuantGroup;
        float lo = gw[0];
        float hi = gw[0];
        for (std::size_t i = 1; i < kQuantGroup; ++i) {
            lo = std::min(lo, gw[i]);
            hi = std::max(hi, gw[i]);
        }
        if (format == WeightFormat::Q8) {
            const float amax = std::max(std::fabs(lo), std::fabs(hi));
            const unsigned short s16 = float_to_f16(amax / 127.0f);
            const float s = f16_to_float(s16);
            scales[g] = s16;
            signed char* dst = reinterpret_cast<signed char*>(data) + g * kQuantGroup;
            for (std::size_t i = 0; i < kQuantGroup; ++i) {
                int q = s > 0.0f ? static_cast<int>(std::lround(gw[i] / s)) : 0;
                q = std::max(-127, std::min(127, q));
                dst[i] = static_cast<signed char>(q);
            }
        } else {
            const unsigned short m16 = float_to_f16(lo);
            const float mn = f16_to_float(m16);
            const unsigned short s16 = float_to_f16((hi - mn) / 15.0f);
            const float s = f16_to_float(s16);
            scales[g] = s16;
            mins[g] = m16;
            unsigned char* dst = data + g * (kQuantGroup / 2);
            for (std::size_t i = 0; i < kQuantGroup; i += 2) {
                int q0 = s > 0.0f ? static_cast<int>(std::lround((gw[i] - mn) / s)) : 0;
                int q1 = s > 0.0f ? static_cast<int>(std::lround((gw[i + 1] - mn) / s)) : 0;
                q0 = std::max(0, std::min(15, q0));
                q1 = std::max(0, std::min(15, q1));
                dst[i / 2] = static_cast<unsigned char>(q0 | (q1 << 4));
            }
        }
    }
}

}

void pack_rows(const Matrix& m, std::size_t row_begin, std::size_t row_end, WeightFormat format, unsigned char* data,
               unsigned short* scales, unsigned short* mins, unsigned threads) {
    if (row_end > m.rows || row_begin > row_end) throw std::runtime_error("pack_rows got a bad row range");
    if (format != WeightFormat::BF16 && (m.cols % kQuantGroup) != 0) {
        throw std::runtime_error("quantized weights need the column count to be a multiple of 32");
    }
    const std::size_t count = row_end - row_begin;
    const std::size_t row_bytes = packed_data_bytes(format, 1, m.cols);
    const std::size_t row_groups = format == WeightFormat::BF16 ? 0 : m.cols / kQuantGroup;
    const std::size_t block = 16;
    const std::size_t tasks = (count + block - 1) / block;
    auto body = [&](std::size_t t) {
        std::vector<float> buffer(m.cols);
        const std::size_t r0 = t * block;
        const std::size_t r1 = std::min(r0 + block, count);
        for (std::size_t r = r0; r < r1; ++r) {
            pack_one_row(m, row_begin + r, format, data + r * row_bytes, scales ? scales + r * row_groups : nullptr,
                         mins ? mins + r * row_groups : nullptr, buffer);
        }
    };
    aik::parallel_for(tasks, std::max(1u, threads), body);
}

}
}
