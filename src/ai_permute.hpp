#pragma once

#include <cstddef>
#include <cmath>
#include <vector>

#ifdef __CUDACC__
#define CSY_PERMUTE_HD __host__ __device__
#else
#define CSY_PERMUTE_HD
#endif

namespace csy {
namespace ai {
namespace permute {

constexpr std::size_t kTranspose = 0;
constexpr std::size_t kPatchify = 1;

CSY_PERMUTE_HD inline std::size_t source_index(const std::size_t* g, std::size_t k) {
    if (g[0] == kTranspose) {
        const std::size_t rows = g[1], cols = g[2];
        return (k % rows) * cols + k / rows;
    }
    const std::size_t channels = g[1], frames = g[2], height = g[3], width = g[4];
    const std::size_t pt = g[5], ph = g[6], pw = g[7];
    (void)channels;
    const std::size_t per_patch = pt * ph * pw;
    const std::size_t features = g[1] * per_patch;
    const std::size_t token = k / features;
    const std::size_t feature = k % features;
    const std::size_t nw = width / pw, nh = height / ph;
    const std::size_t tw = token % nw, th = (token / nw) % nh, tt = token / (nw * nh);
    const std::size_t c = feature / per_patch;
    const std::size_t rem = feature % per_patch;
    const std::size_t dt = rem / (ph * pw), dh = (rem / pw) % ph, dw = rem % pw;
    return ((c * frames + tt * pt + dt) * height + th * ph + dh) * width + tw * pw + dw;
}

inline std::size_t patch_tokens(const std::size_t* g) {
    return (g[2] / g[5]) * (g[3] / g[6]) * (g[4] / g[7]);
}

inline std::size_t patch_features(const std::size_t* g) {
    return g[1] * g[5] * g[6] * g[7];
}

inline std::vector<double> position_table(std::size_t t, std::size_t d, std::size_t grid_width) {
    std::vector<double> table(t * d, 0.0);
    if (grid_width == 0) {
        for (std::size_t pos = 0; pos < t; ++pos) {
            for (std::size_t i = 0; i < d; ++i) {
                const double rate = std::pow(10000.0, -static_cast<double>(i - i % 2) / static_cast<double>(d));
                const double angle = static_cast<double>(pos) * rate;
                table[pos * d + i] = i % 2 == 0 ? std::sin(angle) : std::cos(angle);
            }
        }
        return table;
    }
    const std::size_t half = d / 2;
    for (std::size_t pos = 0; pos < t; ++pos) {
        const std::size_t row = pos / grid_width, col = pos % grid_width;
        for (std::size_t i = 0; i < d; ++i) {
            const std::size_t axis_pos = i < half ? row : col;
            const std::size_t j = i < half ? i : i - half;
            const double rate = std::pow(10000.0, -static_cast<double>(j - j % 2) / static_cast<double>(half));
            const double angle = static_cast<double>(axis_pos) * rate;
            table[pos * d + i] = j % 2 == 0 ? std::sin(angle) : std::cos(angle);
        }
    }
    return table;
}

}
}
}
