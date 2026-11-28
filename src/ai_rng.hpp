#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace csy {

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t random_below(uint64_t& state, uint64_t bound) {
    const uint64_t threshold = static_cast<uint64_t>(-bound) % bound;
    uint64_t random;
    do { random = splitmix64(state); } while (random < threshold);
    return random % bound;
}

inline double random_unit(uint64_t& state) {
    return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

template <class T>
void deterministic_shuffle(std::vector<T>& values, uint64_t seed) {
    uint64_t state = seed;
    for (std::size_t i = values.size(); i > 1; --i) {
        std::swap(values[i - 1], values[static_cast<std::size_t>(random_below(state, static_cast<uint64_t>(i)))]);
    }
}

}
