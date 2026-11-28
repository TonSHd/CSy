#pragma once

#include <cstdint>

namespace csy {

constexpr char kExeMagic[8] = {'C', 'S', 'Y', 'E', 'X', 'E', 1, '\n'};
constexpr char kModelMagic[8] = {'C', 'S', 'Y', 'M', 'O', 'D', 1, '\n'};
constexpr std::uint64_t kModelAlign = 4096;
constexpr std::uint64_t kModelTrailerBytes = 32;

}
