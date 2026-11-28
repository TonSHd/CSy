#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace csy {
namespace media {

constexpr std::size_t kMaxSamples = 100000000;

struct Image {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t channels = 0;
    std::vector<float> pixels;
    std::string format;
};

struct Animation {
    std::vector<Image> frames;
    std::vector<double> delays;
};

struct Audio {
    std::size_t rate = 0;
    std::size_t channels = 0;
    std::vector<double> samples;
    std::string format;

    std::size_t frames() const { return channels ? samples.size() / channels : 0; }
};

struct Video {
    std::vector<Image> frames;
    double fps = 0.0;
    std::string format;
};

enum class Resize { Nearest, Bilinear, Area };

std::string detect_image_format(const std::string& bytes);
Image decode_image(const std::string& bytes);
Animation decode_gif(const std::string& bytes);
Audio decode_wav(const std::string& bytes);
Video decode_y4m(const std::string& bytes);

Image convert_channels(const Image& image, std::size_t channels);
Image resize_image(const Image& image, std::size_t height, std::size_t width, Resize mode);

std::vector<double> resample_audio(const std::vector<double>& samples, std::size_t from_rate, std::size_t to_rate);
std::vector<double> mono_mix(const Audio& audio);

struct MelOptions {
    std::size_t n_fft = 400;
    std::size_t hop = 160;
    std::size_t mels = 40;
    double f_min = 0.0;
    double f_max = 0.0;
    double eps = 1e-10;
    bool center = true;
};

std::vector<double> log_mel(const std::vector<double>& mono, std::size_t rate, const MelOptions& options, std::size_t& frames);

}
}
