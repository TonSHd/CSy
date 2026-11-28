#include "media.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace csy {
namespace media {

namespace {

[[noreturn]] void bad(const std::string& message) { throw std::runtime_error("y4m: " + message); }

float clamp01(double v) { return static_cast<float>(std::min(1.0, std::max(0.0, v))); }

}

Video decode_y4m(const std::string& bytes) {
    if (bytes.compare(0, 9, "YUV4MPEG2") != 0) bad("the YUV4MPEG2 signature is missing");
    const std::size_t line_end = bytes.find('\n');
    if (line_end == std::string::npos) bad("the stream header is not terminated");
    std::size_t width = 0, height = 0;
    double num = 30.0, den = 1.0;
    std::string chroma = "420jpeg";
    std::string range;
    std::size_t at = 9;
    while (at < line_end) {
        while (at < line_end && bytes[at] == ' ') ++at;
        if (at >= line_end) break;
        const char tag = bytes[at++];
        std::size_t stop = bytes.find(' ', at);
        if (stop == std::string::npos || stop > line_end) stop = line_end;
        const std::string value = bytes.substr(at, stop - at);
        at = stop;
        try {
            if (tag == 'W') width = static_cast<std::size_t>(std::stoul(value));
            else if (tag == 'H') height = static_cast<std::size_t>(std::stoul(value));
            else if (tag == 'F') {
                const std::size_t colon = value.find(':');
                if (colon == std::string::npos) bad("the frame rate is damaged");
                num = std::stod(value.substr(0, colon));
                den = std::stod(value.substr(colon + 1));
            } else if (tag == 'C') chroma = value;
            else if (tag == 'X' && value.compare(0, 11, "COLORRANGE=") == 0) range = value.substr(11);
        } catch (const std::logic_error&) {
            bad("a stream header value is not a number");
        }
    }
    if (width == 0 || height == 0 || width > 16384 || height > 16384) bad("the frame size is missing or too large");
    if (!(den > 0.0) || !(num > 0.0)) bad("the frame rate is not positive");
    std::size_t cw = width, ch = height, planes = 3;
    bool full_range = false;
    if (chroma == "420jpeg" || chroma == "420mpeg2" || chroma == "420paldv" || chroma == "420") {
        cw = (width + 1) / 2;
        ch = (height + 1) / 2;
        full_range = chroma == "420jpeg";
    } else if (chroma == "422") {
        cw = (width + 1) / 2;
    } else if (chroma == "444") {
    } else if (chroma == "mono") {
        planes = 1;
    } else {
        bad("the chroma format '" + chroma + "' is not supported (use 420, 422, 444, or mono)");
    }
    if (range == "FULL") full_range = true;
    else if (range == "LIMITED") full_range = false;
    else if (!range.empty()) bad("the color range '" + range + "' is not FULL or LIMITED");
    const std::size_t luma = width * height;
    const std::size_t frame_bytes = planes == 1 ? luma : luma + 2 * cw * ch;
    const std::size_t channels = planes == 1 ? 1 : 3;
    Video video;
    video.format = "y4m";
    video.fps = num / den;
    std::size_t pos = line_end + 1;
    while (pos < bytes.size()) {
        if (bytes.compare(pos, 5, "FRAME") != 0) bad("a frame header is missing");
        const std::size_t nl = bytes.find('\n', pos);
        if (nl == std::string::npos) bad("a frame header is not terminated");
        pos = nl + 1;
        if (bytes.size() - pos < frame_bytes) bad("the last frame is truncated");
        if ((video.frames.size() + 1) * luma * channels > kMaxSamples) bad("the video has more than " + std::to_string(kMaxSamples) + " samples");
        const unsigned char* y = reinterpret_cast<const unsigned char*>(bytes.data()) + pos;
        const unsigned char* u = y + luma;
        const unsigned char* v = u + cw * ch;
        Image frame;
        frame.width = width;
        frame.height = height;
        frame.channels = channels;
        frame.format = "y4m";
        frame.pixels.resize(luma * channels);
        for (std::size_t r = 0; r < height; ++r) {
            for (std::size_t c = 0; c < width; ++c) {
                const std::size_t i = r * width + c;
                const double yy = y[i];
                if (channels == 1) {
                    frame.pixels[i] = clamp01(full_range ? yy / 255.0 : (yy - 16.0) / 219.0);
                    continue;
                }
                const std::size_t ci = (chroma == "444" ? r : (chroma == "422" ? r : r / 2)) * cw + (chroma == "444" ? c : c / 2);
                const double cb = u[ci] - 128.0, cr = v[ci] - 128.0;
                double red, green, blue;
                if (full_range) {
                    red = yy + 1.402 * cr;
                    green = yy - 0.344136 * cb - 0.714136 * cr;
                    blue = yy + 1.772 * cb;
                    red /= 255.0;
                    green /= 255.0;
                    blue /= 255.0;
                } else {
                    const double ys = 1.164383 * (yy - 16.0);
                    red = (ys + 1.596027 * cr) / 255.0;
                    green = (ys - 0.391762 * cb - 0.812968 * cr) / 255.0;
                    blue = (ys + 2.017232 * cb) / 255.0;
                }
                frame.pixels[i * 3] = clamp01(red);
                frame.pixels[i * 3 + 1] = clamp01(green);
                frame.pixels[i * 3 + 2] = clamp01(blue);
            }
        }
        video.frames.push_back(std::move(frame));
        pos += frame_bytes;
    }
    if (video.frames.empty()) bad("there are no frames");
    return video;
}

}
}
