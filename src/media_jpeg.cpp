#include "media.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace media {

namespace {

[[noreturn]] void bad(const std::string& message) { throw std::runtime_error("jpeg: " + message); }

const int kZigzag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
                         41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                         30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

struct Huffman {
    bool defined = false;
    int mincode[17] = {};
    int maxcode[18] = {};
    int valptr[17] = {};
    std::vector<unsigned char> values;
};

struct Component {
    int id = 0;
    int h = 1, v = 1;
    int quant = 0;
    int dc_table = 0, ac_table = 0;
    std::size_t blocks_w = 0, blocks_h = 0;
    std::size_t padded_w = 0, padded_h = 0;
    int pred = 0;
    std::vector<float> plane;
};

struct BitReader {
    const unsigned char* d;
    std::size_t n;
    std::size_t pos;
    std::uint32_t acc = 0;
    int bits = 0;
    int marker = 0;

    int bit() {
        if (bits == 0) {
            unsigned char b = 0;
            if (marker == 0 && pos < n) {
                b = d[pos++];
                if (b == 0xFF) {
                    unsigned char next = pos < n ? d[pos] : 0;
                    if (next == 0) {
                        ++pos;
                    } else {
                        marker = next;
                        --pos;
                        b = 0;
                    }
                }
            } else if (marker == 0 && pos >= n) {
                bad("the scan data ends early");
            }
            acc = b;
            bits = 8;
        }
        --bits;
        return (acc >> bits) & 1;
    }

    int receive(int count) {
        int v = 0;
        for (int i = 0; i < count; ++i) v = (v << 1) | bit();
        return v;
    }

    void reset() {
        bits = 0;
        acc = 0;
    }
};

int extend(int v, int t) { return t == 0 ? 0 : (v < (1 << (t - 1)) ? v - (1 << t) + 1 : v); }

int decode_symbol(BitReader& r, const Huffman& h) {
    if (!h.defined) bad("a scan uses a Huffman table that was never defined");
    int code = 0;
    for (int len = 1; len <= 16; ++len) {
        code = (code << 1) | r.bit();
        if (h.maxcode[len] >= 0 && code <= h.maxcode[len] && code >= h.mincode[len]) {
            const int index = h.valptr[len] + code - h.mincode[len];
            if (index < 0 || static_cast<std::size_t>(index) >= h.values.size()) bad("a Huffman code is damaged");
            return h.values[static_cast<std::size_t>(index)];
        }
    }
    bad("a Huffman code is damaged");
}

void idct8x8(const float* in, float* out) {
    static float table[8][8];
    static bool ready = false;
    if (!ready) {
        for (int x = 0; x < 8; ++x) {
            for (int u = 0; u < 8; ++u) {
                table[x][u] = static_cast<float>((u == 0 ? std::sqrt(0.5) : 1.0) * std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16.0) * 0.5);
            }
        }
        ready = true;
    }
    float tmp[64];
    for (int v = 0; v < 8; ++v) {
        for (int x = 0; x < 8; ++x) {
            float s = 0;
            for (int u = 0; u < 8; ++u) s += table[x][u] * in[v * 8 + u];
            tmp[v * 8 + x] = s;
        }
    }
    for (int x = 0; x < 8; ++x) {
        for (int y = 0; y < 8; ++y) {
            float s = 0;
            for (int v = 0; v < 8; ++v) s += table[y][v] * tmp[v * 8 + x];
            out[y * 8 + x] = s;
        }
    }
}

}

Image decode_jpeg(const std::string& bytes) {
    const unsigned char* d = reinterpret_cast<const unsigned char*>(bytes.data());
    const std::size_t n = bytes.size();
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) bad("the start marker is missing");
    std::size_t pos = 2;
    int quant[4][64] = {};
    bool quant_set[4] = {false, false, false, false};
    Huffman dc[4], ac[4];
    std::vector<Component> comps;
    std::size_t width = 0, height = 0;
    int restart = 0;
    int hmax = 1, vmax = 1;
    bool frame = false, scanned = false;
    int adobe_transform = -1;
    bool jfif = false;
    while (pos + 4 <= n) {
        if (scanned) {
            while (pos < n && d[pos] != 0xFF) ++pos;
            if (pos + 4 > n) break;
        }
        if (d[pos] != 0xFF) bad("a marker is expected but not found");
        while (pos < n && d[pos] == 0xFF) ++pos;
        if (pos >= n) break;
        const int marker = d[pos++];
        if (marker == 0xD9) break;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > n) bad("the file is truncated");
        const std::size_t length = (d[pos] << 8) | d[pos + 1];
        if (length < 2 || pos + length > n) bad("a segment runs past the end of the file");
        const unsigned char* seg = d + pos + 2;
        const std::size_t seg_len = length - 2;
        if (marker == 0xDB) {
            std::size_t at = 0;
            while (at < seg_len) {
                const int pq = seg[at] >> 4, tq = seg[at] & 15;
                ++at;
                if (tq > 3 || pq > 1) bad("a quantization table is damaged");
                const std::size_t need = pq ? 128 : 64;
                if (seg_len - at < need) bad("a quantization table is truncated");
                for (int i = 0; i < 64; ++i) quant[tq][kZigzag[i]] = pq ? (seg[at + 2 * i] << 8) | seg[at + 2 * i + 1] : seg[at + i];
                at += need;
                quant_set[tq] = true;
            }
        } else if (marker == 0xC4) {
            std::size_t at = 0;
            while (at < seg_len) {
                if (seg_len - at < 17) bad("a Huffman table is truncated");
                const int tc = seg[at] >> 4, th = seg[at] & 15;
                if (tc > 1 || th > 3) bad("a Huffman table is damaged");
                int counts[17];
                int total = 0;
                for (int i = 1; i <= 16; ++i) {
                    counts[i] = seg[at + i];
                    total += counts[i];
                }
                at += 17;
                if (total > 256 || seg_len - at < static_cast<std::size_t>(total)) bad("a Huffman table is truncated");
                Huffman& h = tc ? ac[th] : dc[th];
                h = Huffman();
                h.values.assign(seg + at, seg + at + total);
                at += static_cast<std::size_t>(total);
                int code = 0, k = 0;
                for (int len = 1; len <= 16; ++len) {
                    h.valptr[len] = k;
                    h.mincode[len] = code;
                    code += counts[len];
                    k += counts[len];
                    h.maxcode[len] = counts[len] ? code - 1 : -1;
                    code <<= 1;
                }
                h.defined = true;
            }
        } else if (marker == 0xC0 || marker == 0xC1) {
            if (frame) bad("it has more than one frame");
            if (seg_len < 6) bad("the frame header is truncated");
            if (seg[0] != 8) bad("only 8-bit samples are supported");
            height = (seg[1] << 8) | seg[2];
            width = (seg[3] << 8) | seg[4];
            const int count = seg[5];
            if (width == 0 || height == 0) bad("the image has no pixels (a height of 0 is not supported)");
            if (width > 65535 || width * height > kMaxSamples / 3) bad("the image is too large");
            if (count != 1 && count != 3) bad("only grayscale and 3-component color images are supported");
            if (seg_len < 6 + static_cast<std::size_t>(count) * 3) bad("the frame header is truncated");
            for (int i = 0; i < count; ++i) {
                Component c;
                c.id = seg[6 + 3 * i];
                c.h = seg[7 + 3 * i] >> 4;
                c.v = seg[7 + 3 * i] & 15;
                c.quant = seg[8 + 3 * i];
                if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4 || c.quant > 3) bad("a component description is invalid");
                hmax = std::max(hmax, c.h);
                vmax = std::max(vmax, c.v);
                comps.push_back(c);
            }
            frame = true;
        } else if (marker == 0xC2 || marker == 0xC3 || (marker >= 0xC5 && marker <= 0xCF && marker != 0xC8 && marker != 0xCC)) {
            bad("this kind of JPEG (progressive, lossless, or arithmetic coded) is not supported; save it as baseline");
        } else if (marker == 0xDD) {
            if (seg_len < 2) bad("the restart interval is truncated");
            restart = (seg[0] << 8) | seg[1];
        } else if (marker == 0xE0) {
            if (seg_len >= 5 && !std::memcmp(seg, "JFIF", 4)) jfif = true;
        } else if (marker == 0xEE) {
            if (seg_len >= 12 && !std::memcmp(seg, "Adobe", 5)) adobe_transform = seg[11];
        } else if (marker == 0xDA) {
            if (!frame) bad("a scan comes before the frame header");
            if (seg_len < 1) bad("the scan header is truncated");
            const int ns = seg[0];
            if (ns < 1 || ns > static_cast<int>(comps.size()) || seg_len < 4 + static_cast<std::size_t>(ns) * 2) bad("the scan header is damaged");
            std::vector<int> order;
            for (int i = 0; i < ns; ++i) {
                const int id = seg[1 + 2 * i];
                int found = -1;
                for (std::size_t c = 0; c < comps.size(); ++c) {
                    if (comps[c].id == id) found = static_cast<int>(c);
                }
                if (found < 0) bad("a scan refers to a component that does not exist");
                comps[static_cast<std::size_t>(found)].dc_table = seg[2 + 2 * i] >> 4;
                comps[static_cast<std::size_t>(found)].ac_table = seg[2 + 2 * i] & 15;
                if (comps[static_cast<std::size_t>(found)].dc_table > 3 || comps[static_cast<std::size_t>(found)].ac_table > 3) bad("a scan uses an invalid table number");
                order.push_back(found);
            }
            const std::size_t mcux = (width + 8 * static_cast<std::size_t>(hmax) - 1) / (8 * static_cast<std::size_t>(hmax));
            const std::size_t mcuy = (height + 8 * static_cast<std::size_t>(vmax) - 1) / (8 * static_cast<std::size_t>(vmax));
            for (Component& c : comps) {
                if (c.plane.empty()) {
                    c.padded_w = mcux * static_cast<std::size_t>(c.h) * 8;
                    c.padded_h = mcuy * static_cast<std::size_t>(c.v) * 8;
                    c.blocks_w = (((width * static_cast<std::size_t>(c.h) + static_cast<std::size_t>(hmax) - 1) / static_cast<std::size_t>(hmax)) + 7) / 8;
                    c.blocks_h = (((height * static_cast<std::size_t>(c.v) + static_cast<std::size_t>(vmax) - 1) / static_cast<std::size_t>(vmax)) + 7) / 8;
                    c.plane.assign(c.padded_w * c.padded_h, 0.0f);
                }
            }
            BitReader br{d, n, pos + length};
            for (const int ci : order) comps[static_cast<std::size_t>(ci)].pred = 0;
            const bool single = ns == 1;
            std::size_t total_mcus;
            if (single) {
                const Component& c = comps[static_cast<std::size_t>(order[0])];
                total_mcus = c.blocks_w * c.blocks_h;
            } else {
                total_mcus = mcux * mcuy;
            }
            int until_restart = restart;
            int expected_rst = 0;
            const auto decode_block = [&](Component& c, std::size_t bx, std::size_t by) {
                if (!quant_set[c.quant]) bad("a component uses a quantization table that was never defined");
                float coef[64] = {};
                const int t = decode_symbol(br, dc[c.dc_table]);
                if (t > 16) bad("a DC coefficient is damaged");
                c.pred += extend(br.receive(t), t);
                coef[0] = static_cast<float>(c.pred * quant[c.quant][0]);
                for (int k = 1; k < 64;) {
                    const int rs = decode_symbol(br, ac[c.ac_table]);
                    const int r = rs >> 4, s = rs & 15;
                    if (s == 0) {
                        if (r != 15) break;
                        k += 16;
                        continue;
                    }
                    k += r;
                    if (k > 63) bad("an AC coefficient runs past the block");
                    const int z = kZigzag[k];
                    coef[z] = static_cast<float>(extend(br.receive(s), s) * quant[c.quant][z]);
                    ++k;
                }
                float pixels[64];
                idct8x8(coef, pixels);
                for (int y = 0; y < 8; ++y) {
                    for (int x = 0; x < 8; ++x) {
                        c.plane[(by * 8 + static_cast<std::size_t>(y)) * c.padded_w + bx * 8 + static_cast<std::size_t>(x)] = pixels[y * 8 + x] + 128.0f;
                    }
                }
            };
            for (std::size_t m = 0; m < total_mcus; ++m) {
                if (restart && until_restart == 0) {
                    br.reset();
                    if (br.marker == 0) {
                        while (br.pos + 1 < n && !(d[br.pos] == 0xFF && d[br.pos + 1] >= 0xD0 && d[br.pos + 1] <= 0xD7)) ++br.pos;
                    }
                    if (br.pos + 1 >= n || d[br.pos] != 0xFF || d[br.pos + 1] != 0xD0 + expected_rst) bad("a restart marker is missing");
                    br.pos += 2;
                    br.marker = 0;
                    expected_rst = (expected_rst + 1) & 7;
                    for (const int ci : order) comps[static_cast<std::size_t>(ci)].pred = 0;
                    until_restart = restart;
                }
                if (single) {
                    Component& c = comps[static_cast<std::size_t>(order[0])];
                    decode_block(c, m % c.blocks_w, m / c.blocks_w);
                } else {
                    const std::size_t mx = m % mcux, my = m / mcux;
                    for (const int ci : order) {
                        Component& c = comps[static_cast<std::size_t>(ci)];
                        for (int v = 0; v < c.v; ++v) {
                            for (int h = 0; h < c.h; ++h) {
                                decode_block(c, mx * static_cast<std::size_t>(c.h) + static_cast<std::size_t>(h),
                                             my * static_cast<std::size_t>(c.v) + static_cast<std::size_t>(v));
                            }
                        }
                    }
                }
                if (restart) --until_restart;
            }
            scanned = true;
            pos = br.pos;
            if (br.marker) pos = br.pos;
            continue;
        }
        pos += length;
    }
    if (!frame || !scanned) bad("there is no image data");
    Image image;
    image.width = width;
    image.height = height;
    image.channels = comps.size();
    image.format = "jpeg";
    image.pixels.assign(width * height * comps.size(), 0.0f);
    std::vector<std::vector<float>> full(comps.size());
    for (std::size_t ci = 0; ci < comps.size(); ++ci) {
        const Component& c = comps[ci];
        full[ci].assign(width * height, 0.0f);
        const std::size_t cw = (width * static_cast<std::size_t>(c.h) + static_cast<std::size_t>(hmax) - 1) / static_cast<std::size_t>(hmax);
        const std::size_t ch = (height * static_cast<std::size_t>(c.v) + static_cast<std::size_t>(vmax) - 1) / static_cast<std::size_t>(vmax);
        const int fx = hmax / c.h, fy = vmax / c.v;
        if (hmax % c.h != 0 || vmax % c.v != 0) bad("a component has a sampling factor that does not divide the largest one");
        const auto sample = [&](std::ptrdiff_t x, std::ptrdiff_t y) {
            x = std::max<std::ptrdiff_t>(0, std::min<std::ptrdiff_t>(x, static_cast<std::ptrdiff_t>(cw) - 1));
            y = std::max<std::ptrdiff_t>(0, std::min<std::ptrdiff_t>(y, static_cast<std::ptrdiff_t>(ch) - 1));
            return c.plane[static_cast<std::size_t>(y) * c.padded_w + static_cast<std::size_t>(x)];
        };
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                float v;
                if (fx == 1 && fy == 1) {
                    v = sample(static_cast<std::ptrdiff_t>(x), static_cast<std::ptrdiff_t>(y));
                } else if (fx == 2 && fy == 1) {
                    const std::ptrdiff_t sx = static_cast<std::ptrdiff_t>(x / 2);
                    const std::ptrdiff_t nb = x % 2 ? sx + 1 : sx - 1;
                    v = (3.0f * sample(sx, static_cast<std::ptrdiff_t>(y)) + sample(nb, static_cast<std::ptrdiff_t>(y))) / 4.0f;
                } else if (fx == 2 && fy == 2) {
                    const std::ptrdiff_t sx = static_cast<std::ptrdiff_t>(x / 2), sy = static_cast<std::ptrdiff_t>(y / 2);
                    const std::ptrdiff_t nx = x % 2 ? sx + 1 : sx - 1, ny = y % 2 ? sy + 1 : sy - 1;
                    const float near_row = (3.0f * sample(sx, sy) + sample(nx, sy)) / 4.0f;
                    const float far_row = (3.0f * sample(sx, ny) + sample(nx, ny)) / 4.0f;
                    v = (3.0f * near_row + far_row) / 4.0f;
                } else {
                    v = sample(static_cast<std::ptrdiff_t>(x / static_cast<std::size_t>(fx)), static_cast<std::ptrdiff_t>(y / static_cast<std::size_t>(fy)));
                }
                full[ci][y * width + x] = v;
            }
        }
    }
    const bool ycc = comps.size() == 3 && adobe_transform != 0 && (jfif || adobe_transform == 1 || adobe_transform == -1);
    (void)jfif;
    const auto clamp01 = [](float v) { return std::min(1.0f, std::max(0.0f, std::round(v)) / 255.0f); };
    for (std::size_t i = 0; i < width * height; ++i) {
        if (comps.size() == 1) {
            image.pixels[i] = clamp01(full[0][i]);
        } else if (ycc) {
            const float y = full[0][i], cb = full[1][i] - 128.0f, cr = full[2][i] - 128.0f;
            image.pixels[i * 3] = clamp01(y + 1.402f * cr);
            image.pixels[i * 3 + 1] = clamp01(y - 0.344136f * cb - 0.714136f * cr);
            image.pixels[i * 3 + 2] = clamp01(y + 1.772f * cb);
        } else {
            for (int s = 0; s < 3; ++s) image.pixels[i * 3 + static_cast<std::size_t>(s)] = clamp01(full[static_cast<std::size_t>(s)][i]);
        }
    }
    return image;
}

}
}
