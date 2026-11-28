#include "media.hpp"

#include "compress.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace media {

Image decode_jpeg(const std::string& bytes);

namespace {

[[noreturn]] void bad(const std::string& format, const std::string& message) {
    throw std::runtime_error(format + ": " + message);
}

void check_size(const std::string& format, std::size_t width, std::size_t height, std::size_t channels) {
    if (width == 0 || height == 0) bad(format, "the image has no pixels");
    if (width > 100000 || height > 100000) bad(format, "the image is larger than 100000 pixels on a side");
    if (width * height > kMaxSamples / channels) bad(format, "the image has more than " + std::to_string(kMaxSamples) + " samples");
}

const unsigned char* bytes_of(const std::string& s) { return reinterpret_cast<const unsigned char*>(s.data()); }

std::uint32_t be32(const unsigned char* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) | (static_cast<std::uint32_t>(p[2]) << 8) | p[3];
}

std::uint32_t le32(const unsigned char* p) {
    return p[0] | (static_cast<std::uint32_t>(p[1]) << 8) | (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint32_t le16(const unsigned char* p) { return p[0] | (static_cast<std::uint32_t>(p[1]) << 8); }

std::uint32_t crc32_of(const unsigned char* data, std::size_t n) {
    static std::uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = true;
    }
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) c = table[(c ^ data[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

int paeth(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    return pb <= pc ? b : c;
}

struct PngPass {
    std::size_t x0, y0, dx, dy;
};

void unfilter(std::vector<unsigned char>& row, const std::vector<unsigned char>& prev, int filter, std::size_t bpp) {
    const std::size_t n = row.size();
    switch (filter) {
        case 0: break;
        case 1:
            for (std::size_t i = bpp; i < n; ++i) row[i] = static_cast<unsigned char>(row[i] + row[i - bpp]);
            break;
        case 2:
            for (std::size_t i = 0; i < n; ++i) row[i] = static_cast<unsigned char>(row[i] + prev[i]);
            break;
        case 3:
            for (std::size_t i = 0; i < n; ++i) {
                const int left = i >= bpp ? row[i - bpp] : 0;
                row[i] = static_cast<unsigned char>(row[i] + ((left + prev[i]) >> 1));
            }
            break;
        case 4:
            for (std::size_t i = 0; i < n; ++i) {
                const int left = i >= bpp ? row[i - bpp] : 0;
                const int up_left = i >= bpp ? prev[i - bpp] : 0;
                row[i] = static_cast<unsigned char>(row[i] + paeth(left, prev[i], up_left));
            }
            break;
        default: bad("png", "a row uses an unknown filter");
    }
}

Image decode_png(const std::string& bytes) {
    const unsigned char* d = bytes_of(bytes);
    const std::size_t n = bytes.size();
    if (n < 33 || std::memcmp(d, "\x89PNG\r\n\x1a\n", 8) != 0) bad("png", "the signature is missing");
    std::size_t pos = 8;
    std::size_t width = 0, height = 0;
    int depth = 0, color = 0, interlace = 0;
    std::vector<unsigned char> palette, alpha_table, idat;
    bool header = false, ended = false;
    while (pos + 12 <= n && !ended) {
        const std::size_t length = be32(d + pos);
        if (length > n - pos - 12) bad("png", "a chunk runs past the end of the file");
        const unsigned char* type = d + pos + 4;
        const unsigned char* body = d + pos + 8;
        if (crc32_of(type, length + 4) != be32(body + length)) bad("png", "a chunk checksum does not match, the file is corrupt");
        if (!std::memcmp(type, "IHDR", 4)) {
            if (length != 13) bad("png", "the header chunk is damaged");
            width = be32(body);
            height = be32(body + 4);
            depth = body[8];
            color = body[9];
            interlace = body[12];
            if (body[10] != 0 || body[11] != 0 || interlace > 1) bad("png", "it uses a compression or filter method that is not defined");
            header = true;
        } else if (!std::memcmp(type, "PLTE", 4)) {
            if (length % 3 != 0 || length > 768) bad("png", "the palette is damaged");
            palette.assign(body, body + length);
        } else if (!std::memcmp(type, "tRNS", 4)) {
            alpha_table.assign(body, body + length);
        } else if (!std::memcmp(type, "IDAT", 4)) {
            if (idat.size() + length > (1ULL << 31)) bad("png", "the image data is too large");
            idat.insert(idat.end(), body, body + length);
        } else if (!std::memcmp(type, "IEND", 4)) {
            ended = true;
        } else if (!(type[0] & 0x20)) {
            bad("png", "it has a required chunk this decoder does not know");
        }
        pos += 12 + length;
    }
    if (!header) bad("png", "the header chunk is missing");
    if (idat.empty()) bad("png", "there is no image data");
    std::size_t samples = 0;
    const bool depth_ok = (color == 0 && (depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) ||
                          (color == 3 && (depth == 1 || depth == 2 || depth == 4 || depth == 8)) ||
                          ((color == 2 || color == 4 || color == 6) && (depth == 8 || depth == 16));
    if (!depth_ok) bad("png", "it has a color type and bit depth that cannot go together");
    if (color == 0 || color == 3) samples = 1;
    else if (color == 2) samples = 3;
    else if (color == 4) samples = 2;
    else if (color == 6) samples = 4;
    else bad("png", "it has an unknown color type");
    if (color == 3 && palette.empty()) bad("png", "the palette is missing");
    const std::size_t out_channels = color == 3 ? (alpha_table.empty() ? 3 : 4) : samples;
    check_size("png", width, height, std::max<std::size_t>(out_channels, samples));
    const std::size_t bits_pp = samples * static_cast<std::size_t>(depth);
    const std::size_t bpp = std::max<std::size_t>(1, bits_pp / 8);
    std::vector<PngPass> passes;
    if (interlace) {
        passes = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
    } else {
        passes = {{0, 0, 1, 1}};
    }
    std::size_t raw_size = 0;
    std::vector<std::pair<std::size_t, std::size_t>> dims;
    for (const PngPass& p : passes) {
        const std::size_t pw = width > p.x0 ? (width - p.x0 + p.dx - 1) / p.dx : 0;
        const std::size_t ph = height > p.y0 ? (height - p.y0 + p.dy - 1) / p.dy : 0;
        dims.push_back({pw, ph});
        if (pw && ph) raw_size += ph * (1 + (pw * bits_pp + 7) / 8);
    }
    std::vector<unsigned char> raw(raw_size);
    try {
        compress::gzip_decompress(idat.data(), idat.size(), raw.data(), raw.size());
    } catch (const std::runtime_error& e) {
        bad("png", std::string("the image data is damaged (") + e.what() + ")");
    }
    Image image;
    image.width = width;
    image.height = height;
    image.channels = out_channels;
    image.format = "png";
    image.pixels.assign(width * height * out_channels, 0.0f);
    const float max_value = depth == 16 ? 65535.0f : 255.0f;
    std::size_t at = 0;
    for (std::size_t pass = 0; pass < passes.size(); ++pass) {
        const std::size_t pw = dims[pass].first, ph = dims[pass].second;
        if (!pw || !ph) continue;
        const std::size_t stride = (pw * bits_pp + 7) / 8;
        std::vector<unsigned char> prev(stride, 0), row(stride);
        for (std::size_t y = 0; y < ph; ++y) {
            const int filter = raw[at++];
            std::copy(raw.begin() + static_cast<std::ptrdiff_t>(at), raw.begin() + static_cast<std::ptrdiff_t>(at + stride), row.begin());
            at += stride;
            unfilter(row, prev, filter, bpp);
            for (std::size_t x = 0; x < pw; ++x) {
                float values[4] = {0, 0, 0, 0};
                if (depth == 16) {
                    for (std::size_t s = 0; s < samples; ++s) {
                        values[s] = static_cast<float>((row[(x * samples + s) * 2] << 8) | row[(x * samples + s) * 2 + 1]) / max_value;
                    }
                } else if (depth == 8) {
                    if (color == 3) {
                        const std::size_t index = row[x];
                        if (index * 3 + 2 >= palette.size()) bad("png", "a pixel points outside the palette");
                        for (int s = 0; s < 3; ++s) values[s] = palette[index * 3 + s] / 255.0f;
                        if (out_channels == 4) values[3] = (index < alpha_table.size() ? alpha_table[index] : 255) / 255.0f;
                    } else {
                        for (std::size_t s = 0; s < samples; ++s) values[s] = row[x * samples + s] / 255.0f;
                    }
                } else {
                    const std::size_t bit = x * static_cast<std::size_t>(depth);
                    const unsigned shift = 8 - static_cast<unsigned>(depth) - static_cast<unsigned>(bit % 8);
                    const unsigned mask = (1u << depth) - 1;
                    const unsigned v = (row[bit / 8] >> shift) & mask;
                    if (color == 3) {
                        if (v * 3 + 2 >= palette.size()) bad("png", "a pixel points outside the palette");
                        for (int s = 0; s < 3; ++s) values[s] = palette[v * 3 + s] / 255.0f;
                        if (out_channels == 4) values[3] = (v < alpha_table.size() ? alpha_table[v] : 255) / 255.0f;
                    } else {
                        values[0] = static_cast<float>(v) / static_cast<float>(mask);
                    }
                }
                const std::size_t px = passes[pass].x0 + x * passes[pass].dx;
                const std::size_t py = passes[pass].y0 + y * passes[pass].dy;
                float* out = &image.pixels[(py * width + px) * out_channels];
                for (std::size_t s = 0; s < out_channels; ++s) out[s] = values[s];
            }
            prev = row;
        }
    }
    return image;
}

Image decode_bmp(const std::string& bytes) {
    const unsigned char* d = bytes_of(bytes);
    const std::size_t n = bytes.size();
    if (n < 26 || d[0] != 'B' || d[1] != 'M') bad("bmp", "the signature is missing");
    const std::size_t data_at = le32(d + 10);
    const std::size_t header = le32(d + 14);
    if (header < 12 || 14 + header > n) bad("bmp", "the header is damaged");
    long long width, height;
    unsigned planes, depth;
    std::uint32_t compression = 0, colors = 0;
    std::size_t entry = 4;
    if (header == 12) {
        width = le16(d + 18);
        height = le16(d + 20);
        planes = le16(d + 22);
        depth = le16(d + 24);
        entry = 3;
    } else {
        if (header < 40) bad("bmp", "it has a header kind this decoder does not know");
        width = static_cast<std::int32_t>(le32(d + 18));
        height = static_cast<std::int32_t>(le32(d + 22));
        planes = le16(d + 26);
        depth = le16(d + 28);
        compression = le32(d + 30);
        colors = le32(d + 46);
    }
    if (planes != 1) bad("bmp", "the plane count must be 1");
    const bool top_down = height < 0;
    const std::size_t h = static_cast<std::size_t>(top_down ? -height : height);
    if (width <= 0) bad("bmp", "the width is not positive");
    const std::size_t w = static_cast<std::size_t>(width);
    if (compression != 0) bad("bmp", "only uncompressed pixel data is supported");
    if (depth != 1 && depth != 4 && depth != 8 && depth != 24 && depth != 32) bad("bmp", "the bit depth " + std::to_string(depth) + " is not supported");
    check_size("bmp", w, h, 3);
    std::vector<unsigned char> palette;
    if (depth <= 8) {
        const std::size_t count = colors ? colors : (1u << depth);
        if (count > 256) bad("bmp", "the palette is too large");
        const std::size_t table_at = 14 + header;
        if (table_at + count * entry > n) bad("bmp", "the palette is truncated");
        for (std::size_t i = 0; i < count; ++i) {
            palette.push_back(d[table_at + i * entry + 2]);
            palette.push_back(d[table_at + i * entry + 1]);
            palette.push_back(d[table_at + i * entry]);
        }
    }
    const std::size_t stride = ((w * depth + 31) / 32) * 4;
    if (data_at > n || stride * h > n - data_at) bad("bmp", "the pixel data is truncated");
    Image image;
    image.width = w;
    image.height = h;
    image.channels = 3;
    image.format = "bmp";
    image.pixels.assign(w * h * 3, 0.0f);
    for (std::size_t y = 0; y < h; ++y) {
        const unsigned char* row = d + data_at + (top_down ? y : h - 1 - y) * stride;
        for (std::size_t x = 0; x < w; ++x) {
            float* out = &image.pixels[(y * w + x) * 3];
            if (depth == 24 || depth == 32) {
                const std::size_t step = depth / 8;
                out[0] = row[x * step + 2] / 255.0f;
                out[1] = row[x * step + 1] / 255.0f;
                out[2] = row[x * step] / 255.0f;
            } else {
                const std::size_t bit = x * depth;
                const unsigned shift = 8 - depth - static_cast<unsigned>(bit % 8);
                const unsigned idx = (row[bit / 8] >> shift) & ((1u << depth) - 1);
                if (idx * 3 + 2 >= palette.size()) bad("bmp", "a pixel points outside the palette");
                for (int s = 0; s < 3; ++s) out[s] = palette[idx * 3 + s] / 255.0f;
            }
        }
    }
    return image;
}

struct PnmReader {
    const unsigned char* d;
    std::size_t n;
    std::size_t pos = 2;

    void skip() {
        while (pos < n) {
            if (d[pos] == '#') {
                while (pos < n && d[pos] != '\n') ++pos;
            } else if (std::isspace(d[pos])) {
                ++pos;
            } else {
                break;
            }
        }
    }
    std::size_t number() {
        skip();
        if (pos >= n || !std::isdigit(d[pos])) bad("pnm", "a number is missing");
        std::size_t v = 0;
        while (pos < n && std::isdigit(d[pos])) {
            v = v * 10 + (d[pos] - '0');
            if (v > 100000000) bad("pnm", "a number is too large");
            ++pos;
        }
        return v;
    }
};

Image decode_pnm(const std::string& bytes) {
    PnmReader r{bytes_of(bytes), bytes.size()};
    const int kind = bytes[1] - '0';
    if (kind < 1 || kind > 6) bad("pnm", "the magic number is not P1 to P6");
    const std::size_t w = r.number(), h = r.number();
    const bool bitmap = kind == 1 || kind == 4;
    const std::size_t maxval = bitmap ? 1 : r.number();
    if (maxval == 0 || maxval > 65535) bad("pnm", "the maximum value must be 1 to 65535");
    const std::size_t channels = (kind == 3 || kind == 6) ? 3 : 1;
    check_size("pnm", w, h, channels);
    Image image;
    image.width = w;
    image.height = h;
    image.channels = channels;
    image.format = "pnm";
    image.pixels.assign(w * h * channels, 0.0f);
    const std::size_t total = w * h * channels;
    if (kind <= 3) {
        for (std::size_t i = 0; i < total; ++i) {
            r.skip();
            std::size_t v;
            if (kind == 1) {
                if (r.pos >= r.n || (r.d[r.pos] != '0' && r.d[r.pos] != '1')) bad("pnm", "a bitmap value is not 0 or 1");
                v = r.d[r.pos++] == '0' ? 1 : 0;
            } else {
                v = r.number();
                if (v > maxval) bad("pnm", "a sample is larger than the maximum value");
            }
            image.pixels[i] = static_cast<float>(v) / static_cast<float>(maxval);
        }
        return image;
    }
    if (r.pos >= r.n || !std::isspace(r.d[r.pos])) bad("pnm", "the header is damaged");
    ++r.pos;
    if (kind == 4) {
        const std::size_t stride = (w + 7) / 8;
        if (r.n - r.pos < stride * h) bad("pnm", "the pixel data is truncated");
        for (std::size_t y = 0; y < h; ++y) {
            for (std::size_t x = 0; x < w; ++x) {
                const bool set = (r.d[r.pos + y * stride + x / 8] >> (7 - x % 8)) & 1;
                image.pixels[y * w + x] = set ? 0.0f : 1.0f;
            }
        }
        return image;
    }
    const std::size_t unit = maxval > 255 ? 2 : 1;
    if (r.n - r.pos < total * unit) bad("pnm", "the pixel data is truncated");
    for (std::size_t i = 0; i < total; ++i) {
        const std::size_t v = unit == 2 ? (r.d[r.pos + 2 * i] << 8) | r.d[r.pos + 2 * i + 1] : r.d[r.pos + i];
        if (v > maxval) bad("pnm", "a sample is larger than the maximum value");
        image.pixels[i] = static_cast<float>(v) / static_cast<float>(maxval);
    }
    return image;
}

struct GifReader {
    const unsigned char* d;
    std::size_t n;
    std::size_t pos = 0;

    unsigned char byte() {
        if (pos >= n) bad("gif", "the file is truncated");
        return d[pos++];
    }
    unsigned word() {
        const unsigned lo = byte();
        return lo | (static_cast<unsigned>(byte()) << 8);
    }
};

std::vector<unsigned char> gif_lzw(const std::vector<unsigned char>& data, unsigned min_code, std::size_t expected) {
    if (min_code < 2 || min_code > 8) bad("gif", "the compression code size is invalid");
    const unsigned clear = 1u << min_code, end = clear + 1;
    std::vector<std::uint16_t> prefix(4096);
    std::vector<unsigned char> suffix(4096), stack;
    std::vector<unsigned char> out;
    out.reserve(expected);
    unsigned code_size = min_code + 1, next = end + 1;
    int prev = -1;
    std::uint32_t acc = 0;
    unsigned bits = 0;
    std::size_t at = 0;
    unsigned char first = 0;
    for (unsigned i = 0; i < clear; ++i) suffix[i] = static_cast<unsigned char>(i);
    while (out.size() < expected) {
        while (bits < code_size) {
            if (at >= data.size()) return out;
            acc |= static_cast<std::uint32_t>(data[at++]) << bits;
            bits += 8;
        }
        const unsigned code = acc & ((1u << code_size) - 1);
        acc >>= code_size;
        bits -= code_size;
        if (code == clear) {
            code_size = min_code + 1;
            next = end + 1;
            prev = -1;
            continue;
        }
        if (code == end) break;
        if (prev < 0) {
            if (code >= clear) bad("gif", "the compressed data is damaged");
            out.push_back(static_cast<unsigned char>(code));
            first = static_cast<unsigned char>(code);
            prev = static_cast<int>(code);
            continue;
        }
        unsigned current = code;
        stack.clear();
        if (code >= next) {
            if (code > next) bad("gif", "the compressed data is damaged");
            stack.push_back(first);
            current = static_cast<unsigned>(prev);
        }
        while (current >= clear) {
            if (current >= 4096) bad("gif", "the compressed data is damaged");
            stack.push_back(suffix[current]);
            current = prefix[current];
        }
        first = suffix[current];
        stack.push_back(first);
        for (auto it = stack.rbegin(); it != stack.rend(); ++it) out.push_back(*it);
        if (next < 4096) {
            prefix[next] = static_cast<std::uint16_t>(prev);
            suffix[next] = first;
            ++next;
            if (next == (1u << code_size) && code_size < 12) ++code_size;
        }
        prev = static_cast<int>(code);
    }
    return out;
}

}

std::string detect_image_format(const std::string& bytes) {
    if (bytes.size() >= 8 && !std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8)) return "png";
    if (bytes.size() >= 3 && static_cast<unsigned char>(bytes[0]) == 0xFF && static_cast<unsigned char>(bytes[1]) == 0xD8) return "jpeg";
    if (bytes.size() >= 6 && (!std::memcmp(bytes.data(), "GIF87a", 6) || !std::memcmp(bytes.data(), "GIF89a", 6))) return "gif";
    if (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M') return "bmp";
    if (bytes.size() >= 3 && bytes[0] == 'P' && bytes[1] >= '1' && bytes[1] <= '6' && std::isspace(static_cast<unsigned char>(bytes[2]))) return "pnm";
    return "";
}

Animation decode_gif(const std::string& bytes) {
    GifReader r{bytes_of(bytes), bytes.size()};
    if (bytes.size() < 13 || (std::memcmp(bytes.data(), "GIF87a", 6) && std::memcmp(bytes.data(), "GIF89a", 6))) bad("gif", "the signature is missing");
    r.pos = 6;
    const std::size_t sw = r.word(), sh = r.word();
    const unsigned flags = r.byte();
    const unsigned background = r.byte();
    r.byte();
    check_size("gif", sw, sh, 3);
    std::vector<unsigned char> global;
    if (flags & 0x80) {
        const std::size_t count = static_cast<std::size_t>(1) << ((flags & 7) + 1);
        for (std::size_t i = 0; i < count * 3; ++i) global.push_back(r.byte());
    }
    std::vector<float> canvas(sw * sh * 3, 0.0f);
    (void)background;
    Animation anim;
    int transparent = -1, disposal = 0;
    double delay = 0.0;
    while (r.pos < r.n) {
        const unsigned char block = r.byte();
        if (block == 0x3B) break;
        if (block == 0x21) {
            const unsigned char label = r.byte();
            if (label == 0xF9) {
                const unsigned size = r.byte();
                if (size != 4) bad("gif", "a graphic control block is damaged");
                const unsigned f = r.byte();
                disposal = (f >> 2) & 7;
                delay = r.word() * 10.0;
                transparent = (f & 1) ? r.byte() : (r.byte(), -1);
                r.byte();
            } else {
                for (unsigned size = r.byte(); size; size = r.byte()) r.pos += size;
                if (r.pos > r.n) bad("gif", "the file is truncated");
            }
            continue;
        }
        if (block != 0x2C) bad("gif", "it has a block this decoder does not know");
        const std::size_t x0 = r.word(), y0 = r.word(), w = r.word(), h = r.word();
        const unsigned local_flags = r.byte();
        if (w == 0 || h == 0 || x0 + w > sw || y0 + h > sh) bad("gif", "a frame does not fit inside the screen");
        std::vector<unsigned char> table = global;
        if (local_flags & 0x80) {
            table.clear();
            const std::size_t count = static_cast<std::size_t>(1) << ((local_flags & 7) + 1);
            for (std::size_t i = 0; i < count * 3; ++i) table.push_back(r.byte());
        }
        if (table.empty()) bad("gif", "a frame has no color table");
        const unsigned min_code = r.byte();
        std::vector<unsigned char> packed;
        for (unsigned size = r.byte(); size; size = r.byte()) {
            if (r.pos + size > r.n) bad("gif", "the file is truncated");
            packed.insert(packed.end(), r.d + r.pos, r.d + r.pos + size);
            r.pos += size;
        }
        const std::vector<unsigned char> indices = gif_lzw(packed, min_code, w * h);
        if (indices.size() < w * h) bad("gif", "a frame has less pixel data than its size needs");
        const std::vector<float> before = canvas;
        std::vector<std::size_t> rows(h);
        if (local_flags & 0x40) {
            std::size_t k = 0;
            for (const auto& pass : {std::pair<std::size_t, std::size_t>{0, 8}, {4, 8}, {2, 4}, {1, 2}}) {
                for (std::size_t y = pass.first; y < h; y += pass.second) rows[k++] = y;
            }
        } else {
            for (std::size_t y = 0; y < h; ++y) rows[y] = y;
        }
        for (std::size_t i = 0; i < h; ++i) {
            for (std::size_t x = 0; x < w; ++x) {
                const unsigned idx = indices[i * w + x];
                if (static_cast<int>(idx) == transparent) continue;
                if (idx * 3 + 2 >= table.size()) bad("gif", "a pixel points outside the color table");
                float* out = &canvas[((y0 + rows[i]) * sw + x0 + x) * 3];
                for (int s = 0; s < 3; ++s) out[s] = table[idx * 3 + s] / 255.0f;
            }
        }
        Image frame;
        frame.width = sw;
        frame.height = sh;
        frame.channels = 3;
        frame.format = "gif";
        frame.pixels = canvas;
        anim.frames.push_back(std::move(frame));
        anim.delays.push_back(delay);
        if (anim.frames.size() * sw * sh * 3 > kMaxSamples) bad("gif", "the animation has more than " + std::to_string(kMaxSamples) + " samples");
        if (disposal == 2) {
            for (std::size_t y = 0; y < h; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    float* out = &canvas[((y0 + y) * sw + x0 + x) * 3];
                    out[0] = out[1] = out[2] = 0.0f;
                }
            }
        } else if (disposal == 3) {
            canvas = before;
        }
        transparent = -1;
        disposal = 0;
        delay = 0.0;
    }
    if (anim.frames.empty()) bad("gif", "there are no frames");
    return anim;
}

Image decode_image(const std::string& bytes) {
    const std::string format = detect_image_format(bytes);
    if (format == "png") return decode_png(bytes);
    if (format == "jpeg") return decode_jpeg(bytes);
    if (format == "gif") return decode_gif(bytes).frames.front();
    if (format == "bmp") return decode_bmp(bytes);
    if (format == "pnm") return decode_pnm(bytes);
    throw std::runtime_error("the file is not a PNG, JPEG, GIF, BMP, or PNM image");
}

Image convert_channels(const Image& image, std::size_t channels) {
    if (channels == image.channels) return image;
    if (channels != 1 && channels != 3) throw std::runtime_error("channels must be 1 or 3");
    Image out;
    out.width = image.width;
    out.height = image.height;
    out.channels = channels;
    out.format = image.format;
    out.pixels.resize(image.width * image.height * channels);
    const std::size_t c = image.channels;
    for (std::size_t i = 0; i < image.width * image.height; ++i) {
        const float* in = &image.pixels[i * c];
        float* o = &out.pixels[i * channels];
        if (channels == 1) {
            if (c == 1 || c == 2) o[0] = in[0];
            else o[0] = 0.299f * in[0] + 0.587f * in[1] + 0.114f * in[2];
        } else if (c <= 2) {
            o[0] = o[1] = o[2] = in[0];
        } else {
            o[0] = in[0];
            o[1] = in[1];
            o[2] = in[2];
        }
    }
    return out;
}

Image resize_image(const Image& image, std::size_t height, std::size_t width, Resize mode) {
    if (height == 0 || width == 0 || height > 100000 || width > 100000 || height * width * image.channels > kMaxSamples) {
        throw std::runtime_error("the target size is not valid");
    }
    Image out;
    out.width = width;
    out.height = height;
    out.channels = image.channels;
    out.format = image.format;
    out.pixels.assign(width * height * image.channels, 0.0f);
    const std::size_t c = image.channels;
    const double sy = static_cast<double>(image.height) / static_cast<double>(height);
    const double sx = static_cast<double>(image.width) / static_cast<double>(width);
    if (mode == Resize::Nearest) {
        for (std::size_t y = 0; y < height; ++y) {
            const std::size_t iy = std::min(image.height - 1, static_cast<std::size_t>(std::floor((static_cast<double>(y) + 0.5) * sy)));
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t ix = std::min(image.width - 1, static_cast<std::size_t>(std::floor((static_cast<double>(x) + 0.5) * sx)));
                for (std::size_t k = 0; k < c; ++k) out.pixels[(y * width + x) * c + k] = image.pixels[(iy * image.width + ix) * c + k];
            }
        }
        return out;
    }
    if (mode == Resize::Bilinear) {
        for (std::size_t y = 0; y < height; ++y) {
            const double fy = std::max(0.0, (static_cast<double>(y) + 0.5) * sy - 0.5);
            const std::size_t y0 = std::min(image.height - 1, static_cast<std::size_t>(fy));
            const std::size_t y1 = std::min(image.height - 1, y0 + 1);
            const double wy = fy - static_cast<double>(y0);
            for (std::size_t x = 0; x < width; ++x) {
                const double fx = std::max(0.0, (static_cast<double>(x) + 0.5) * sx - 0.5);
                const std::size_t x0 = std::min(image.width - 1, static_cast<std::size_t>(fx));
                const std::size_t x1 = std::min(image.width - 1, x0 + 1);
                const double wx = fx - static_cast<double>(x0);
                for (std::size_t k = 0; k < c; ++k) {
                    const double top = image.pixels[(y0 * image.width + x0) * c + k] * (1.0 - wx) + image.pixels[(y0 * image.width + x1) * c + k] * wx;
                    const double bottom = image.pixels[(y1 * image.width + x0) * c + k] * (1.0 - wx) + image.pixels[(y1 * image.width + x1) * c + k] * wx;
                    out.pixels[(y * width + x) * c + k] = static_cast<float>(top * (1.0 - wy) + bottom * wy);
                }
            }
        }
        return out;
    }
    std::vector<double> temp(image.height * width * c, 0.0);
    for (std::size_t x = 0; x < width; ++x) {
        const double lo = static_cast<double>(x) * sx, hi = static_cast<double>(x + 1) * sx;
        const std::size_t first = static_cast<std::size_t>(std::floor(lo));
        const std::size_t last = std::min(image.width - 1, static_cast<std::size_t>(std::ceil(hi)) - 1);
        for (std::size_t y = 0; y < image.height; ++y) {
            for (std::size_t k = 0; k < c; ++k) {
                double sum = 0.0;
                for (std::size_t i = first; i <= last; ++i) {
                    const double w = std::min(hi, static_cast<double>(i + 1)) - std::max(lo, static_cast<double>(i));
                    sum += w * image.pixels[(y * image.width + i) * c + k];
                }
                temp[(y * width + x) * c + k] = sum / sx;
            }
        }
    }
    for (std::size_t y = 0; y < height; ++y) {
        const double lo = static_cast<double>(y) * sy, hi = static_cast<double>(y + 1) * sy;
        const std::size_t first = static_cast<std::size_t>(std::floor(lo));
        const std::size_t last = std::min(image.height - 1, static_cast<std::size_t>(std::ceil(hi)) - 1);
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t k = 0; k < c; ++k) {
                double sum = 0.0;
                for (std::size_t i = first; i <= last; ++i) {
                    const double w = std::min(hi, static_cast<double>(i + 1)) - std::max(lo, static_cast<double>(i));
                    sum += w * temp[(i * width + x) * c + k];
                }
                out.pixels[(y * width + x) * c + k] = static_cast<float>(sum / sy);
            }
        }
    }
    return out;
}

}
}
