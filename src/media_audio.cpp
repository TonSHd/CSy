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

[[noreturn]] void bad(const std::string& message) { throw std::runtime_error("wav: " + message); }

std::uint32_t le32(const unsigned char* p) {
    return p[0] | (static_cast<std::uint32_t>(p[1]) << 8) | (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint32_t le16(const unsigned char* p) { return p[0] | (static_cast<std::uint32_t>(p[1]) << 8); }

const double kPi = 3.14159265358979323846;

void fft(std::vector<double>& re, std::vector<double>& im) {
    const std::size_t n = re.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double angle = -2.0 * kPi / static_cast<double>(len);
        for (std::size_t i = 0; i < n; i += len) {
            for (std::size_t k = 0; k < len / 2; ++k) {
                const double wr = std::cos(angle * static_cast<double>(k)), wi = std::sin(angle * static_cast<double>(k));
                const std::size_t a = i + k, b = i + k + len / 2;
                const double tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
}

double hz_to_mel(double f) { return 2595.0 * std::log10(1.0 + f / 700.0); }
double mel_to_hz(double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); }

}

Audio decode_wav(const std::string& bytes) {
    const unsigned char* d = reinterpret_cast<const unsigned char*>(bytes.data());
    const std::size_t n = bytes.size();
    if (n < 12 || std::memcmp(d, "RIFF", 4) || std::memcmp(d + 8, "WAVE", 4)) bad("the RIFF/WAVE header is missing");
    std::size_t pos = 12;
    unsigned format = 0, channels = 0, bits = 0, block = 0;
    std::size_t rate = 0;
    bool have_fmt = false;
    const unsigned char* data = nullptr;
    std::size_t data_size = 0;
    while (pos + 8 <= n) {
        std::size_t size = le32(d + pos + 4);
        const unsigned char* body = d + pos + 8;
        const bool is_data = !std::memcmp(d + pos, "data", 4);
        if (size > n - pos - 8) {
            if (!is_data) bad("a chunk runs past the end of the file");
            size = n - pos - 8;
        }
        if (!std::memcmp(d + pos, "fmt ", 4)) {
            if (size < 16) bad("the format chunk is too short");
            format = le16(body);
            channels = le16(body + 2);
            rate = le32(body + 4);
            block = le16(body + 12);
            bits = le16(body + 14);
            if (format == 0xFFFE) {
                if (size < 26) bad("the extensible format chunk is too short");
                format = le16(body + 24);
            }
            have_fmt = true;
        } else if (is_data) {
            data = body;
            data_size = size;
            break;
        }
        pos += 8 + size + (size & 1);
    }
    if (!have_fmt) bad("the format chunk is missing");
    if (!data) bad("the data chunk is missing");
    if (channels < 1 || channels > 64) bad("the channel count must be 1 to 64");
    if (rate < 1000 || rate > 768000) bad("the sample rate must be 1000 to 768000 Hz");
    if (format != 1 && format != 3) bad("only PCM and IEEE float samples are supported (format code " + std::to_string(format) + ")");
    const bool is_float = format == 3;
    if (is_float ? (bits != 32 && bits != 64) : (bits != 8 && bits != 16 && bits != 24 && bits != 32)) {
        bad(std::string("it has ") + std::to_string(bits) + "-bit " + (is_float ? "float" : "PCM") + " samples, which are not supported");
    }
    const std::size_t bytes_per = bits / 8;
    if (block != bytes_per * channels) bad("the block size does not match the sample size");
    const std::size_t frames = data_size / block;
    if (frames == 0) bad("there are no samples");
    if (frames * channels > kMaxSamples) bad("the file has more than " + std::to_string(kMaxSamples) + " samples");
    Audio audio;
    audio.rate = rate;
    audio.channels = channels;
    audio.format = "wav";
    audio.samples.resize(frames * channels);
    for (std::size_t i = 0; i < frames * channels; ++i) {
        const unsigned char* p = data + i * bytes_per;
        double v;
        if (is_float) {
            if (bits == 32) {
                float f;
                std::memcpy(&f, p, 4);
                v = f;
            } else {
                std::memcpy(&v, p, 8);
            }
            if (!std::isfinite(v)) bad("a sample is not finite");
        } else if (bits == 8) {
            v = (static_cast<int>(p[0]) - 128) / 128.0;
        } else if (bits == 16) {
            v = static_cast<std::int16_t>(le16(p)) / 32768.0;
        } else if (bits == 24) {
            std::int32_t x = static_cast<std::int32_t>(p[0] | (p[1] << 8) | (p[2] << 16));
            if (x & 0x800000) x -= 0x1000000;
            v = x / 8388608.0;
        } else {
            v = static_cast<std::int32_t>(le32(p)) / 2147483648.0;
        }
        audio.samples[i] = v;
    }
    return audio;
}

std::vector<double> mono_mix(const Audio& audio) {
    const std::size_t frames = audio.frames();
    std::vector<double> out(frames, 0.0);
    for (std::size_t f = 0; f < frames; ++f) {
        double sum = 0.0;
        for (std::size_t c = 0; c < audio.channels; ++c) sum += audio.samples[f * audio.channels + c];
        out[f] = sum / static_cast<double>(audio.channels);
    }
    return out;
}

std::vector<double> resample_audio(const std::vector<double>& samples, std::size_t from_rate, std::size_t to_rate) {
    if (from_rate == to_rate || samples.empty()) return samples;
    if (from_rate == 0 || to_rate == 0) throw std::runtime_error("sample rates must be positive");
    const double ratio = static_cast<double>(to_rate) / static_cast<double>(from_rate);
    const std::size_t out_n = static_cast<std::size_t>(std::floor(static_cast<double>(samples.size()) * ratio));
    if (out_n == 0 || out_n > kMaxSamples) throw std::runtime_error("the resampled audio would have an invalid length");
    const double cutoff = std::min(1.0, ratio);
    const int half = 16;
    std::vector<double> out(out_n);
    for (std::size_t i = 0; i < out_n; ++i) {
        const double center = static_cast<double>(i) / ratio;
        const std::ptrdiff_t lo = static_cast<std::ptrdiff_t>(std::ceil(center - half / cutoff));
        const std::ptrdiff_t hi = static_cast<std::ptrdiff_t>(std::floor(center + half / cutoff));
        double sum = 0.0, weight = 0.0;
        for (std::ptrdiff_t k = lo; k <= hi; ++k) {
            if (k < 0 || k >= static_cast<std::ptrdiff_t>(samples.size())) continue;
            const double x = (static_cast<double>(k) - center) * cutoff;
            const double sinc = x == 0.0 ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double window = 0.5 + 0.5 * std::cos(kPi * x / half);
            const double w = sinc * window * cutoff;
            sum += w * samples[static_cast<std::size_t>(k)];
            weight += w;
        }
        out[i] = weight != 0.0 ? sum / weight : 0.0;
    }
    return out;
}

std::vector<double> log_mel(const std::vector<double>& mono, std::size_t rate, const MelOptions& o, std::size_t& frames) {
    if (o.n_fft < 2 || o.n_fft > 65536 || o.hop < 1 || o.hop > o.n_fft * 4 || o.mels < 1 || o.mels > 1024) {
        throw std::runtime_error("the spectrogram settings are out of range");
    }
    const double f_max = o.f_max > 0.0 ? o.f_max : static_cast<double>(rate) / 2.0;
    if (!(o.f_min >= 0.0) || !(f_max > o.f_min) || f_max > static_cast<double>(rate) / 2.0 + 1e-9) {
        throw std::runtime_error("f_min and f_max must satisfy 0 <= f_min < f_max <= rate / 2");
    }
    const std::size_t bins = o.n_fft / 2 + 1;
    std::vector<double> padded;
    const std::size_t pad = o.center ? o.n_fft / 2 : 0;
    const std::size_t len = mono.size();
    if (o.center && len <= pad) throw std::runtime_error("the audio is shorter than half an FFT window");
    if (!o.center && len < o.n_fft) throw std::runtime_error("the audio is shorter than one FFT window");
    padded.resize(len + 2 * pad);
    for (std::size_t i = 0; i < padded.size(); ++i) {
        std::ptrdiff_t k = static_cast<std::ptrdiff_t>(i) - static_cast<std::ptrdiff_t>(pad);
        if (k < 0) k = -k;
        if (k >= static_cast<std::ptrdiff_t>(len)) k = 2 * (static_cast<std::ptrdiff_t>(len) - 1) - k;
        padded[i] = mono[static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, k))];
    }
    frames = 1 + (padded.size() - o.n_fft) / o.hop;
    if (frames * o.mels > kMaxSamples) throw std::runtime_error("the spectrogram would be too large");
    std::vector<double> window(o.n_fft);
    for (std::size_t i = 0; i < o.n_fft; ++i) window[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(o.n_fft));
    std::vector<double> bank(o.mels * bins, 0.0);
    const double m_lo = hz_to_mel(o.f_min), m_hi = hz_to_mel(f_max);
    std::vector<double> points(o.mels + 2);
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i] = mel_to_hz(m_lo + (m_hi - m_lo) * static_cast<double>(i) / static_cast<double>(o.mels + 1));
    }
    for (std::size_t m = 0; m < o.mels; ++m) {
        for (std::size_t b = 0; b < bins; ++b) {
            const double f = static_cast<double>(b) * static_cast<double>(rate) / static_cast<double>(o.n_fft);
            const double up = (f - points[m]) / (points[m + 1] - points[m]);
            const double down = (points[m + 2] - f) / (points[m + 2] - points[m + 1]);
            bank[m * bins + b] = std::max(0.0, std::min(up, down));
        }
    }
    const bool pow2 = (o.n_fft & (o.n_fft - 1)) == 0;
    std::vector<double> cos_table, sin_table;
    if (!pow2) {
        cos_table.resize(o.n_fft);
        sin_table.resize(o.n_fft);
        for (std::size_t i = 0; i < o.n_fft; ++i) {
            cos_table[i] = std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(o.n_fft));
            sin_table[i] = std::sin(2.0 * kPi * static_cast<double>(i) / static_cast<double>(o.n_fft));
        }
    }
    std::vector<double> out(o.mels * frames);
    std::vector<double> re(o.n_fft), im(o.n_fft), power(bins);
    for (std::size_t f = 0; f < frames; ++f) {
        for (std::size_t i = 0; i < o.n_fft; ++i) {
            re[i] = padded[f * o.hop + i] * window[i];
            im[i] = 0.0;
        }
        if (pow2) {
            fft(re, im);
            for (std::size_t b = 0; b < bins; ++b) power[b] = re[b] * re[b] + im[b] * im[b];
        } else {
            for (std::size_t b = 0; b < bins; ++b) {
                double sr = 0.0, si = 0.0;
                for (std::size_t i = 0; i < o.n_fft; ++i) {
                    const std::size_t k = (b * i) % o.n_fft;
                    sr += re[i] * cos_table[k];
                    si -= re[i] * sin_table[k];
                }
                power[b] = sr * sr + si * si;
            }
        }
        for (std::size_t m = 0; m < o.mels; ++m) {
            double sum = 0.0;
            for (std::size_t b = 0; b < bins; ++b) sum += bank[m * bins + b] * power[b];
            out[m * frames + f] = std::log(sum + o.eps);
        }
    }
    return out;
}

}
}
