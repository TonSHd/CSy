#pragma once

#include "llm_model.hpp"

#include <cstddef>

namespace csy {
namespace llm {

constexpr std::size_t kQuantGroup = 32;

enum class WeightFormat { BF16 = 0, Q8 = 1, Q4 = 2 };

std::size_t packed_data_bytes(WeightFormat format, std::size_t rows, std::size_t cols);
std::size_t packed_scale_count(WeightFormat format, std::size_t rows, std::size_t cols);

void pack_rows(const Matrix& m, std::size_t row_begin, std::size_t row_end, WeightFormat format, unsigned char* data,
               unsigned short* scales, unsigned short* mins, unsigned threads);

unsigned short float_to_f16(float v);
unsigned short float_to_bf16(float v);

void row_to_floats(const Matrix& m, std::size_t row, float* out);

}
}
