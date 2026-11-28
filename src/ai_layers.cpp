#include "ai_layers.hpp"
#include "ai_permute.hpp"

#include "ai_gemm.hpp"
#include "ai_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace csy {
namespace aig {
namespace {

constexpr double kSqrt2 = 1.4142135623730950488;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;
constexpr double kLeakySlope = 0.01;
constexpr std::size_t kConvChunks = 8;

template <class F>
void run_tasks(std::size_t tasks, unsigned threads, F&& body) {
    if (tasks <= 1 || threads <= 1) {
        for (std::size_t t = 0; t < tasks; ++t) body(t);
        return;
    }
    aik::parallel_for(tasks, static_cast<unsigned>(std::min<std::size_t>(threads, tasks)), body);
}

double nl_forward(Nl nl, double z) {
    switch (nl) {
        case Nl::Linear: return z;
        case Nl::Relu: return z > 0.0 ? z : 0.0;
        case Nl::Sigmoid: return 1.0 / (1.0 + std::exp(-z));
        case Nl::Tanh: return std::tanh(z);
        case Nl::Gelu: return 0.5 * z * (1.0 + std::erf(z / kSqrt2));
        case Nl::Silu: return z / (1.0 + std::exp(-z));
        case Nl::LeakyRelu: return z > 0.0 ? z : kLeakySlope * z;
    }
    return z;
}

double nl_derivative(Nl nl, double z, double y) {
    switch (nl) {
        case Nl::Linear: return 1.0;
        case Nl::Relu: return z > 0.0 ? 1.0 : 0.0;
        case Nl::Sigmoid: return y * (1.0 - y);
        case Nl::Tanh: return 1.0 - y * y;
        case Nl::Gelu: return 0.5 * (1.0 + std::erf(z / kSqrt2)) + z * std::exp(-0.5 * z * z) * kInvSqrt2Pi;
        case Nl::Silu: {
            const double s = 1.0 / (1.0 + std::exp(-z));
            return s * (1.0 + z * (1.0 - s));
        }
        case Nl::LeakyRelu: return z > 0.0 ? 1.0 : kLeakySlope;
    }
    return 1.0;
}

std::uint64_t mix64(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double unit_hash(std::uint64_t seed, std::uint64_t stream, std::uint64_t index) {
    const std::uint64_t base = mix64(seed * 0x9e3779b97f4a7c15ULL + mix64(stream + 0xd1b54a32d192ed03ULL));
    const std::uint64_t z = mix64(base + (index + 1) * 0x9e3779b97f4a7c15ULL);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

class ActivationLayer final : public Layer {
public:
    ActivationLayer(Nl nl) : nl_(nl) {}
    std::size_t count_ = 0;
    void forward(const double* x, double* y, const double* const*, const LayerContext&) override {
        for (std::size_t i = 0; i < count_; ++i) y[i] = nl_forward(nl_, x[i]);
    }
    void backward(const double* x, const double* y, const double* dy, double* dx, const double* const*,
                  double* const*, const LayerContext&) override {
        if (!dx) return;
        for (std::size_t i = 0; i < count_; ++i) dx[i] = dy[i] * nl_derivative(nl_, x[i], y[i]);
    }

private:
    Nl nl_;
};

class TokenLinearLayer final : public Layer {
public:
    TokenLinearLayer(const LayerSpec& spec, std::size_t batch)
        : rows_(batch * spec.geo[0]), in_(spec.geo[1]), out_(spec.geo[2]), nl_(spec.nl),
          bias_(spec.geo.size() < 4 || spec.geo[3] == 0) {
        if (nl_ != Nl::Linear) {
            z_.assign(rows_ * out_, 0.0);
            dz_.assign(rows_ * out_, 0.0);
        }
    }
    std::size_t scratch_doubles() const override { return z_.size() + dz_.size(); }
    void forward(const double* x, double* y, const double* const* p, const LayerContext& ctx) override {
        aik::gemm(rows_, out_, in_, x, static_cast<std::ptrdiff_t>(in_), 1, p[0], static_cast<std::ptrdiff_t>(out_), 1,
                  y, static_cast<std::ptrdiff_t>(out_), false, ctx.threads);
        if (bias_) {
            for (std::size_t r = 0; r < rows_; ++r) {
                double* row = y + r * out_;
                for (std::size_t o = 0; o < out_; ++o) row[o] += p[1][o];
            }
        }
        if (nl_ != Nl::Linear) {
            std::copy(y, y + rows_ * out_, z_.begin());
            for (std::size_t i = 0; i < rows_ * out_; ++i) y[i] = nl_forward(nl_, z_[i]);
        }
    }
    void backward(const double* x, const double* y, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext& ctx) override {
        const double* dz = dy;
        if (nl_ != Nl::Linear) {
            for (std::size_t i = 0; i < rows_ * out_; ++i) dz_[i] = dy[i] * nl_derivative(nl_, z_[i], y[i]);
            dz = dz_.data();
        }
        aik::gemm(in_, out_, rows_, x, 1, static_cast<std::ptrdiff_t>(in_), dz, static_cast<std::ptrdiff_t>(out_), 1,
                  g[0], static_cast<std::ptrdiff_t>(out_), false, ctx.threads);
        if (bias_) {
            std::fill(g[1], g[1] + out_, 0.0);
            for (std::size_t r = 0; r < rows_; ++r) {
                const double* row = dz + r * out_;
                for (std::size_t o = 0; o < out_; ++o) g[1][o] += row[o];
            }
        }
        if (dx) {
            aik::gemm(rows_, in_, out_, dz, static_cast<std::ptrdiff_t>(out_), 1, p[0], 1,
                      static_cast<std::ptrdiff_t>(out_), dx, static_cast<std::ptrdiff_t>(in_), false, ctx.threads);
        }
    }

private:
    std::size_t rows_, in_, out_;
    Nl nl_;
    bool bias_;
    std::vector<double> z_, dz_;
};

class LayerNormLayer final : public Layer {
public:
    LayerNormLayer(const LayerSpec& spec, std::size_t batch, bool rms)
        : rows_(batch * spec.geo[0]), d_(spec.geo[1]), eps_(spec.real[0]), rms_(rms),
          centered_(rms && spec.geo.size() > 2 && spec.geo[2] != 0) {
        mean_.assign(rows_, 0.0);
        rstd_.assign(rows_, 0.0);
    }
    std::size_t scratch_doubles() const override { return mean_.size() + rstd_.size(); }
    void forward(const double* x, double* y, const double* const* p, const LayerContext&) override {
        const double* gamma = p[0];
        const double* beta = rms_ ? nullptr : p[1];
        for (std::size_t r = 0; r < rows_; ++r) {
            const double* in = x + r * d_;
            double* out = y + r * d_;
            double mean = 0.0;
            if (!rms_) {
                for (std::size_t j = 0; j < d_; ++j) mean += in[j];
                mean /= static_cast<double>(d_);
            }
            double spread = 0.0;
            for (std::size_t j = 0; j < d_; ++j) {
                const double c = in[j] - mean;
                spread += c * c;
            }
            const double rstd = 1.0 / std::sqrt(spread / static_cast<double>(d_) + eps_);
            mean_[r] = mean;
            rstd_[r] = rstd;
            for (std::size_t j = 0; j < d_; ++j) {
                out[j] = (centered_ ? 1.0 + gamma[j] : gamma[j]) * (in[j] - mean) * rstd + (beta ? beta[j] : 0.0);
            }
        }
    }
    void backward(const double* x, const double*, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext&) override {
        const double* gamma = p[0];
        std::fill(g[0], g[0] + d_, 0.0);
        if (!rms_) std::fill(g[1], g[1] + d_, 0.0);
        const double inv = 1.0 / static_cast<double>(d_);
        for (std::size_t r = 0; r < rows_; ++r) {
            const double* in = x + r * d_;
            const double* up = dy + r * d_;
            const double mean = mean_[r], rstd = rstd_[r];
            double m1 = 0.0, m2 = 0.0;
            for (std::size_t j = 0; j < d_; ++j) {
                const double xhat = (in[j] - mean) * rstd;
                const double dxhat = up[j] * (centered_ ? 1.0 + gamma[j] : gamma[j]);
                m1 += dxhat;
                m2 += dxhat * xhat;
                g[0][j] += up[j] * xhat;
                if (!rms_) g[1][j] += up[j];
            }
            m1 *= inv;
            m2 *= inv;
            if (!dx) continue;
            double* out = dx + r * d_;
            for (std::size_t j = 0; j < d_; ++j) {
                const double xhat = (in[j] - mean) * rstd;
                const double dxhat = up[j] * (centered_ ? 1.0 + gamma[j] : gamma[j]);
                out[j] = rstd * (dxhat - (rms_ ? 0.0 : m1) - xhat * m2);
            }
        }
    }

private:
    std::size_t rows_, d_;
    double eps_;
    bool rms_;
    bool centered_;
    std::vector<double> mean_, rstd_;
};

class BatchNormLayer final : public Layer {
public:
    BatchNormLayer(const LayerSpec& spec, std::size_t batch)
        : batch_(batch), c_(spec.geo[0]), s_(spec.geo[1]), eps_(spec.real[0]), momentum_(spec.real[1]) {
        xhat_.assign(batch_ * c_ * s_, 0.0);
        rstd_.assign(c_, 0.0);
        running_mean_.assign(c_, 0.0);
        running_var_.assign(c_, 1.0);
        pending_mean_.assign(c_, 0.0);
        pending_var_.assign(c_, 0.0);
    }
    std::size_t scratch_doubles() const override { return xhat_.size() + 4 * c_; }
    std::size_t state_size() const override { return 2 * c_; }
    void export_state(double* out) const override {
        std::copy(running_mean_.begin(), running_mean_.end(), out);
        std::copy(running_var_.begin(), running_var_.end(), out + c_);
    }
    void import_state(const double* in) override {
        std::copy(in, in + c_, running_mean_.begin());
        std::copy(in + c_, in + 2 * c_, running_var_.begin());
        pending_ = false;
    }
    void commit() override {
        if (!pending_) return;
        for (std::size_t c = 0; c < c_; ++c) {
            running_mean_[c] = (1.0 - momentum_) * running_mean_[c] + momentum_ * pending_mean_[c];
            running_var_[c] = (1.0 - momentum_) * running_var_[c] + momentum_ * pending_var_[c];
        }
        pending_ = false;
    }
    void forward(const double* x, double* y, const double* const* p, const LayerContext& ctx) override {
        const double n = static_cast<double>(batch_ * s_);
        for (std::size_t c = 0; c < c_; ++c) {
            double mean, var;
            if (ctx.training) {
                mean = 0.0;
                for (std::size_t b = 0; b < batch_; ++b) {
                    const double* in = x + (b * c_ + c) * s_;
                    for (std::size_t s = 0; s < s_; ++s) mean += in[s];
                }
                mean /= n;
                var = 0.0;
                for (std::size_t b = 0; b < batch_; ++b) {
                    const double* in = x + (b * c_ + c) * s_;
                    for (std::size_t s = 0; s < s_; ++s) var += (in[s] - mean) * (in[s] - mean);
                }
                var /= n;
                pending_mean_[c] = mean;
                pending_var_[c] = var * n / (n - 1.0);
            } else {
                mean = running_mean_[c];
                var = running_var_[c];
            }
            const double rstd = 1.0 / std::sqrt(var + eps_);
            rstd_[c] = rstd;
            for (std::size_t b = 0; b < batch_; ++b) {
                const std::size_t base = (b * c_ + c) * s_;
                for (std::size_t s = 0; s < s_; ++s) {
                    const double xhat = (x[base + s] - mean) * rstd;
                    if (ctx.training) xhat_[base + s] = xhat;
                    y[base + s] = p[0][c] * xhat + p[1][c];
                }
            }
        }
        if (ctx.training) pending_ = true;
    }
    void backward(const double*, const double*, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext&) override {
        const double n = static_cast<double>(batch_ * s_);
        for (std::size_t c = 0; c < c_; ++c) {
            double sum_dy = 0.0, sum_dy_xhat = 0.0;
            for (std::size_t b = 0; b < batch_; ++b) {
                const std::size_t base = (b * c_ + c) * s_;
                for (std::size_t s = 0; s < s_; ++s) {
                    sum_dy += dy[base + s];
                    sum_dy_xhat += dy[base + s] * xhat_[base + s];
                }
            }
            g[0][c] = sum_dy_xhat;
            g[1][c] = sum_dy;
            if (!dx) continue;
            const double scale = p[0][c] * rstd_[c] / n;
            for (std::size_t b = 0; b < batch_; ++b) {
                const std::size_t base = (b * c_ + c) * s_;
                for (std::size_t s = 0; s < s_; ++s) {
                    dx[base + s] = scale * (n * dy[base + s] - sum_dy - xhat_[base + s] * sum_dy_xhat);
                }
            }
        }
    }

private:
    std::size_t batch_, c_, s_;
    double eps_, momentum_;
    bool pending_ = false;
    std::vector<double> xhat_, rstd_, running_mean_, running_var_, pending_mean_, pending_var_;
};

class DropoutLayer final : public Layer {
public:
    DropoutLayer(const LayerSpec& spec, std::size_t count) : count_(count), rate_(spec.real[0]), seed_(spec.seed) {}
    bool stochastic() const override { return true; }
    void forward(const double* x, double* y, const double* const*, const LayerContext& ctx) override {
        if (!ctx.training || rate_ == 0.0) {
            std::copy(x, x + count_, y);
            return;
        }
        const double scale = 1.0 / (1.0 - rate_);
        for (std::size_t i = 0; i < count_; ++i) {
            y[i] = unit_hash(seed_, ctx.stream, i) >= rate_ ? x[i] * scale : 0.0;
        }
    }
    void backward(const double*, const double*, const double* dy, double* dx, const double* const*,
                  double* const*, const LayerContext& ctx) override {
        if (!dx) return;
        if (rate_ == 0.0) {
            std::copy(dy, dy + count_, dx);
            return;
        }
        const double scale = 1.0 / (1.0 - rate_);
        for (std::size_t i = 0; i < count_; ++i) {
            dx[i] = unit_hash(seed_, ctx.stream, i) >= rate_ ? dy[i] * scale : 0.0;
        }
    }

private:
    std::size_t count_;
    double rate_;
    std::uint64_t seed_;
};

class EmbeddingLayer final : public Layer {
public:
    EmbeddingLayer(const LayerSpec& spec, std::size_t batch)
        : rows_(batch * spec.geo[0]), vocab_(spec.geo[1]), dim_(spec.geo[2]) {}
    void check_input(const double* input) const override {
        for (std::size_t i = 0; i < rows_; ++i) {
            const double v = input[i];
            if (!(v >= 0.0 && v < static_cast<double>(vocab_) && v == std::floor(v))) {
                char text[40];
                std::snprintf(text, sizeof(text), "%g", v);
                throw std::invalid_argument(std::string("token id ") + text + " at position " + std::to_string(i) +
                                            " is not an integer in 0.." + std::to_string(vocab_ - 1));
            }
        }
    }
    void forward(const double* x, double* y, const double* const* p, const LayerContext&) override {
        for (std::size_t i = 0; i < rows_; ++i) {
            const std::size_t id = static_cast<std::size_t>(x[i]);
            std::copy(p[0] + id * dim_, p[0] + (id + 1) * dim_, y + i * dim_);
        }
    }
    void backward(const double* x, const double*, const double* dy, double*, const double* const*,
                  double* const* g, const LayerContext&) override {
        std::fill(g[0], g[0] + vocab_ * dim_, 0.0);
        for (std::size_t i = 0; i < rows_; ++i) {
            const std::size_t id = static_cast<std::size_t>(x[i]);
            double* row = g[0] + id * dim_;
            const double* up = dy + i * dim_;
            for (std::size_t j = 0; j < dim_; ++j) row[j] += up[j];
        }
    }

private:
    std::size_t rows_, vocab_, dim_;
};

class PosEncodeLayer final : public Layer {
public:
    PosEncodeLayer(const LayerSpec& spec, std::size_t batch) : batch_(batch), t_(spec.geo[0]), d_(spec.geo[1]) {
        table_ = csy::ai::permute::position_table(t_, d_, spec.geo.size() > 2 ? spec.geo[2] : 0);
    }
    void forward(const double* x, double* y, const double* const*, const LayerContext&) override {
        const std::size_t per = t_ * d_;
        for (std::size_t b = 0; b < batch_; ++b) {
            for (std::size_t i = 0; i < per; ++i) y[b * per + i] = x[b * per + i] + table_[i];
        }
    }
    void backward(const double*, const double*, const double* dy, double* dx, const double* const*,
                  double* const*, const LayerContext&) override {
        if (dx) std::copy(dy, dy + batch_ * t_ * d_, dx);
    }

private:
    std::size_t batch_, t_, d_;
    std::vector<double> table_;
};

class PermuteLayer final : public Layer {
public:
    PermuteLayer(const LayerSpec& spec, std::size_t batch) : batch_(batch), width_(spec.in) {
        std::size_t g[8] = {};
        for (std::size_t i = 0; i < spec.geo.size() && i < 8; ++i) g[i] = spec.geo[i];
        source_.resize(width_);
        for (std::size_t k = 0; k < width_; ++k) source_[k] = csy::ai::permute::source_index(g, k);
    }
    void forward(const double* x, double* y, const double* const*, const LayerContext&) override {
        for (std::size_t b = 0; b < batch_; ++b) {
            const double* in = x + b * width_;
            double* out = y + b * width_;
            for (std::size_t k = 0; k < width_; ++k) out[k] = in[source_[k]];
        }
    }
    void backward(const double*, const double*, const double* dy, double* dx, const double* const*,
                  double* const*, const LayerContext&) override {
        if (!dx) return;
        for (std::size_t b = 0; b < batch_; ++b) {
            const double* up = dy + b * width_;
            double* down = dx + b * width_;
            for (std::size_t k = 0; k < width_; ++k) down[source_[k]] = up[k];
        }
    }

private:
    std::size_t batch_, width_;
    std::vector<std::size_t> source_;
};

class PosLearnedLayer final : public Layer {
public:
    PosLearnedLayer(const LayerSpec& spec, std::size_t batch) : batch_(batch), per_(spec.in) {}
    void forward(const double* x, double* y, const double* const* p, const LayerContext&) override {
        for (std::size_t b = 0; b < batch_; ++b) {
            for (std::size_t i = 0; i < per_; ++i) y[b * per_ + i] = x[b * per_ + i] + p[0][i];
        }
    }
    void backward(const double*, const double*, const double* dy, double* dx, const double* const*,
                  double* const* g, const LayerContext&) override {
        std::fill(g[0], g[0] + per_, 0.0);
        for (std::size_t b = 0; b < batch_; ++b) {
            for (std::size_t i = 0; i < per_; ++i) g[0][i] += dy[b * per_ + i];
        }
        if (dx) std::copy(dy, dy + batch_ * per_, dx);
    }

private:
    std::size_t batch_, per_;
};

class ConvLayer final : public Layer {
public:
    ConvLayer(const LayerSpec& spec, std::size_t batch)
        : batch_(batch), c_(spec.geo[0]), h_(spec.geo[1]), w_(spec.geo[2]), oc_(spec.geo[3]), k_(spec.geo[4]),
          stride_(spec.geo[5]), pad_(spec.geo[6]), nl_(spec.nl) {
        oh_ = (h_ + 2 * pad_ - k_) / stride_ + 1;
        ow_ = (w_ + 2 * pad_ - k_) / stride_ + 1;
        ckk_ = c_ * k_ * k_;
        ohw_ = oh_ * ow_;
        if (nl_ != Nl::Linear) {
            z_.assign(batch_ * oc_ * ohw_, 0.0);
            dz_.assign(batch_ * oc_ * ohw_, 0.0);
        }
    }
    std::size_t scratch_doubles() const override {
        return z_.size() + dz_.size() + chunks() * (oc_ * ckk_ + oc_) + chunks() * ckk_ * ohw_ * 2;
    }
    void forward(const double* x, double* y, const double* const* p, const LayerContext& ctx) override {
        const std::size_t parts = chunks();
        run_tasks(parts, ctx.threads, [&](std::size_t part) {
            std::vector<double> col(ckk_ * ohw_);
            for (std::size_t b = part * batch_ / parts; b < (part + 1) * batch_ / parts; ++b) {
                im2col(x + b * c_ * h_ * w_, col.data());
                double* out = y + b * oc_ * ohw_;
                aik::gemm(oc_, ohw_, ckk_, p[0], static_cast<std::ptrdiff_t>(ckk_), 1, col.data(),
                          static_cast<std::ptrdiff_t>(ohw_), 1, out, static_cast<std::ptrdiff_t>(ohw_), false, 1);
                for (std::size_t o = 0; o < oc_; ++o) {
                    for (std::size_t i = 0; i < ohw_; ++i) out[o * ohw_ + i] += p[1][o];
                }
            }
        });
        if (nl_ != Nl::Linear) {
            const std::size_t total = batch_ * oc_ * ohw_;
            std::copy(y, y + total, z_.begin());
            for (std::size_t i = 0; i < total; ++i) y[i] = nl_forward(nl_, z_[i]);
        }
    }
    void backward(const double* x, const double* y, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext& ctx) override {
        const std::size_t total = batch_ * oc_ * ohw_;
        const double* dz = dy;
        if (nl_ != Nl::Linear) {
            for (std::size_t i = 0; i < total; ++i) dz_[i] = dy[i] * nl_derivative(nl_, z_[i], y[i]);
            dz = dz_.data();
        }
        const std::size_t parts = chunks();
        std::vector<std::vector<double>> weight_parts(parts, std::vector<double>(oc_ * ckk_, 0.0));
        std::vector<std::vector<double>> bias_parts(parts, std::vector<double>(oc_, 0.0));
        run_tasks(parts, ctx.threads, [&](std::size_t part) {
            std::vector<double> col(ckk_ * ohw_), dcol(dx ? ckk_ * ohw_ : 0);
            for (std::size_t b = part * batch_ / parts; b < (part + 1) * batch_ / parts; ++b) {
                const double* up = dz + b * oc_ * ohw_;
                im2col(x + b * c_ * h_ * w_, col.data());
                aik::gemm(oc_, ckk_, ohw_, up, static_cast<std::ptrdiff_t>(ohw_), 1, col.data(), 1,
                          static_cast<std::ptrdiff_t>(ohw_), weight_parts[part].data(), static_cast<std::ptrdiff_t>(ckk_),
                          true, 1);
                for (std::size_t o = 0; o < oc_; ++o) {
                    for (std::size_t i = 0; i < ohw_; ++i) bias_parts[part][o] += up[o * ohw_ + i];
                }
                if (dx) {
                    aik::gemm(ckk_, ohw_, oc_, p[0], 1, static_cast<std::ptrdiff_t>(ckk_), up,
                              static_cast<std::ptrdiff_t>(ohw_), 1, dcol.data(), static_cast<std::ptrdiff_t>(ohw_), false, 1);
                    col2im(dcol.data(), dx + b * c_ * h_ * w_);
                }
            }
        });
        std::fill(g[0], g[0] + oc_ * ckk_, 0.0);
        std::fill(g[1], g[1] + oc_, 0.0);
        for (std::size_t part = 0; part < parts; ++part) {
            for (std::size_t i = 0; i < oc_ * ckk_; ++i) g[0][i] += weight_parts[part][i];
            for (std::size_t o = 0; o < oc_; ++o) g[1][o] += bias_parts[part][o];
        }
    }

private:
    std::size_t chunks() const { return std::min(batch_, kConvChunks); }

    void im2col(const double* image, double* col) const {
        for (std::size_t c = 0; c < c_; ++c) {
            for (std::size_t ki = 0; ki < k_; ++ki) {
                for (std::size_t kj = 0; kj < k_; ++kj) {
                    double* row = col + ((c * k_ + ki) * k_ + kj) * ohw_;
                    for (std::size_t oh = 0; oh < oh_; ++oh) {
                        const long long ih = static_cast<long long>(oh * stride_ + ki) - static_cast<long long>(pad_);
                        for (std::size_t ow = 0; ow < ow_; ++ow) {
                            const long long iw = static_cast<long long>(ow * stride_ + kj) - static_cast<long long>(pad_);
                            const bool inside = ih >= 0 && ih < static_cast<long long>(h_) && iw >= 0 && iw < static_cast<long long>(w_);
                            row[oh * ow_ + ow] = inside ? image[(c * h_ + static_cast<std::size_t>(ih)) * w_ + static_cast<std::size_t>(iw)] : 0.0;
                        }
                    }
                }
            }
        }
    }

    void col2im(const double* col, double* image) const {
        std::fill(image, image + c_ * h_ * w_, 0.0);
        for (std::size_t c = 0; c < c_; ++c) {
            for (std::size_t ki = 0; ki < k_; ++ki) {
                for (std::size_t kj = 0; kj < k_; ++kj) {
                    const double* row = col + ((c * k_ + ki) * k_ + kj) * ohw_;
                    for (std::size_t oh = 0; oh < oh_; ++oh) {
                        const long long ih = static_cast<long long>(oh * stride_ + ki) - static_cast<long long>(pad_);
                        if (ih < 0 || ih >= static_cast<long long>(h_)) continue;
                        for (std::size_t ow = 0; ow < ow_; ++ow) {
                            const long long iw = static_cast<long long>(ow * stride_ + kj) - static_cast<long long>(pad_);
                            if (iw < 0 || iw >= static_cast<long long>(w_)) continue;
                            image[(c * h_ + static_cast<std::size_t>(ih)) * w_ + static_cast<std::size_t>(iw)] += row[oh * ow_ + ow];
                        }
                    }
                }
            }
        }
    }

    std::size_t batch_, c_, h_, w_, oc_, k_, stride_, pad_, oh_ = 0, ow_ = 0, ckk_ = 0, ohw_ = 0;
    Nl nl_;
    std::vector<double> z_, dz_;
};

class Conv3dLayer final : public Layer {
public:
    Conv3dLayer(const LayerSpec& spec, std::size_t batch)
        : batch_(batch), c_(spec.geo[0]), t_(spec.geo[1]), h_(spec.geo[2]), w_(spec.geo[3]), oc_(spec.geo[4]),
          kt_(spec.geo[5]), k_(spec.geo[6]), stride_t_(spec.geo[7]), stride_(spec.geo[8]), pad_t_(spec.geo[9]),
          pad_(spec.geo[10]), nl_(spec.nl) {
        ot_ = (t_ + 2 * pad_t_ - kt_) / stride_t_ + 1;
        oh_ = (h_ + 2 * pad_ - k_) / stride_ + 1;
        ow_ = (w_ + 2 * pad_ - k_) / stride_ + 1;
        ckk_ = c_ * kt_ * k_ * k_;
        ohw_ = ot_ * oh_ * ow_;
        if (nl_ != Nl::Linear) {
            z_.assign(batch_ * oc_ * ohw_, 0.0);
            dz_.assign(batch_ * oc_ * ohw_, 0.0);
        }
    }
    std::size_t scratch_doubles() const override {
        return z_.size() + dz_.size() + chunks() * (oc_ * ckk_ + oc_) + chunks() * ckk_ * ohw_ * 2;
    }
    void forward(const double* x, double* y, const double* const* p, const LayerContext& ctx) override {
        const std::size_t parts = chunks();
        const std::size_t volume = c_ * t_ * h_ * w_;
        run_tasks(parts, ctx.threads, [&](std::size_t part) {
            std::vector<double> col(ckk_ * ohw_);
            for (std::size_t b = part * batch_ / parts; b < (part + 1) * batch_ / parts; ++b) {
                im2col(x + b * volume, col.data());
                double* out = y + b * oc_ * ohw_;
                aik::gemm(oc_, ohw_, ckk_, p[0], static_cast<std::ptrdiff_t>(ckk_), 1, col.data(),
                          static_cast<std::ptrdiff_t>(ohw_), 1, out, static_cast<std::ptrdiff_t>(ohw_), false, 1);
                for (std::size_t o = 0; o < oc_; ++o) {
                    for (std::size_t i = 0; i < ohw_; ++i) out[o * ohw_ + i] += p[1][o];
                }
            }
        });
        if (nl_ != Nl::Linear) {
            const std::size_t total = batch_ * oc_ * ohw_;
            std::copy(y, y + total, z_.begin());
            for (std::size_t i = 0; i < total; ++i) y[i] = nl_forward(nl_, z_[i]);
        }
    }
    void backward(const double* x, const double* y, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext& ctx) override {
        const std::size_t total = batch_ * oc_ * ohw_;
        const std::size_t volume = c_ * t_ * h_ * w_;
        const double* dz = dy;
        if (nl_ != Nl::Linear) {
            for (std::size_t i = 0; i < total; ++i) dz_[i] = dy[i] * nl_derivative(nl_, z_[i], y[i]);
            dz = dz_.data();
        }
        const std::size_t parts = chunks();
        std::vector<std::vector<double>> weight_parts(parts, std::vector<double>(oc_ * ckk_, 0.0));
        std::vector<std::vector<double>> bias_parts(parts, std::vector<double>(oc_, 0.0));
        run_tasks(parts, ctx.threads, [&](std::size_t part) {
            std::vector<double> col(ckk_ * ohw_), dcol(dx ? ckk_ * ohw_ : 0);
            for (std::size_t b = part * batch_ / parts; b < (part + 1) * batch_ / parts; ++b) {
                const double* up = dz + b * oc_ * ohw_;
                im2col(x + b * volume, col.data());
                aik::gemm(oc_, ckk_, ohw_, up, static_cast<std::ptrdiff_t>(ohw_), 1, col.data(), 1,
                          static_cast<std::ptrdiff_t>(ohw_), weight_parts[part].data(), static_cast<std::ptrdiff_t>(ckk_),
                          true, 1);
                for (std::size_t o = 0; o < oc_; ++o) {
                    for (std::size_t i = 0; i < ohw_; ++i) bias_parts[part][o] += up[o * ohw_ + i];
                }
                if (dx) {
                    aik::gemm(ckk_, ohw_, oc_, p[0], 1, static_cast<std::ptrdiff_t>(ckk_), up,
                              static_cast<std::ptrdiff_t>(ohw_), 1, dcol.data(), static_cast<std::ptrdiff_t>(ohw_), false, 1);
                    col2im(dcol.data(), dx + b * volume);
                }
            }
        });
        std::fill(g[0], g[0] + oc_ * ckk_, 0.0);
        std::fill(g[1], g[1] + oc_, 0.0);
        for (std::size_t part = 0; part < parts; ++part) {
            for (std::size_t i = 0; i < oc_ * ckk_; ++i) g[0][i] += weight_parts[part][i];
            for (std::size_t o = 0; o < oc_; ++o) g[1][o] += bias_parts[part][o];
        }
    }

private:
    std::size_t chunks() const { return std::min(batch_, kConvChunks); }

    bool locate(std::size_t ot, std::size_t oh, std::size_t ow, std::size_t kti, std::size_t ki, std::size_t kj,
                std::size_t& it, std::size_t& ih, std::size_t& iw) const {
        const long long t = static_cast<long long>(ot * stride_t_ + kti) - static_cast<long long>(pad_t_);
        const long long h = static_cast<long long>(oh * stride_ + ki) - static_cast<long long>(pad_);
        const long long w = static_cast<long long>(ow * stride_ + kj) - static_cast<long long>(pad_);
        if (t < 0 || t >= static_cast<long long>(t_) || h < 0 || h >= static_cast<long long>(h_) || w < 0 ||
            w >= static_cast<long long>(w_)) {
            return false;
        }
        it = static_cast<std::size_t>(t);
        ih = static_cast<std::size_t>(h);
        iw = static_cast<std::size_t>(w);
        return true;
    }

    void im2col(const double* volume, double* col) const {
        std::size_t it = 0, ih = 0, iw = 0;
        for (std::size_t c = 0; c < c_; ++c) {
            for (std::size_t kti = 0; kti < kt_; ++kti) {
                for (std::size_t ki = 0; ki < k_; ++ki) {
                    for (std::size_t kj = 0; kj < k_; ++kj) {
                        double* row = col + (((c * kt_ + kti) * k_ + ki) * k_ + kj) * ohw_;
                        for (std::size_t ot = 0; ot < ot_; ++ot) {
                            for (std::size_t oh = 0; oh < oh_; ++oh) {
                                for (std::size_t ow = 0; ow < ow_; ++ow) {
                                    const bool inside = locate(ot, oh, ow, kti, ki, kj, it, ih, iw);
                                    row[(ot * oh_ + oh) * ow_ + ow] =
                                        inside ? volume[((c * t_ + it) * h_ + ih) * w_ + iw] : 0.0;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    void col2im(const double* col, double* volume) const {
        std::fill(volume, volume + c_ * t_ * h_ * w_, 0.0);
        std::size_t it = 0, ih = 0, iw = 0;
        for (std::size_t c = 0; c < c_; ++c) {
            for (std::size_t kti = 0; kti < kt_; ++kti) {
                for (std::size_t ki = 0; ki < k_; ++ki) {
                    for (std::size_t kj = 0; kj < k_; ++kj) {
                        const double* row = col + (((c * kt_ + kti) * k_ + ki) * k_ + kj) * ohw_;
                        for (std::size_t ot = 0; ot < ot_; ++ot) {
                            for (std::size_t oh = 0; oh < oh_; ++oh) {
                                for (std::size_t ow = 0; ow < ow_; ++ow) {
                                    if (locate(ot, oh, ow, kti, ki, kj, it, ih, iw)) {
                                        volume[((c * t_ + it) * h_ + ih) * w_ + iw] += row[(ot * oh_ + oh) * ow_ + ow];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    std::size_t batch_, c_, t_, h_, w_, oc_, kt_, k_, stride_t_, stride_, pad_t_, pad_;
    std::size_t ot_ = 0, oh_ = 0, ow_ = 0, ckk_ = 0, ohw_ = 0;
    Nl nl_;
    std::vector<double> z_, dz_;
};

class PoolLayer final : public Layer {
public:
    PoolLayer(const LayerSpec& spec, std::size_t batch, bool max)
        : batch_(batch), c_(spec.geo[0]), h_(spec.geo[1]), w_(spec.geo[2]), k_(spec.geo[3]), stride_(spec.geo[4]), max_(max) {
        oh_ = (h_ - k_) / stride_ + 1;
        ow_ = (w_ - k_) / stride_ + 1;
        if (max_) arg_.assign(batch_ * c_ * oh_ * ow_, 0);
    }
    std::size_t scratch_doubles() const override { return arg_.size(); }
    void forward(const double* x, double* y, const double* const*, const LayerContext&) override {
        const double inv = 1.0 / static_cast<double>(k_ * k_);
        for (std::size_t plane = 0; plane < batch_ * c_; ++plane) {
            const double* in = x + plane * h_ * w_;
            for (std::size_t oh = 0; oh < oh_; ++oh) {
                for (std::size_t ow = 0; ow < ow_; ++ow) {
                    double best = -std::numeric_limits<double>::infinity(), sum = 0.0;
                    std::size_t where = 0;
                    for (std::size_t i = 0; i < k_; ++i) {
                        for (std::size_t j = 0; j < k_; ++j) {
                            const std::size_t at = (oh * stride_ + i) * w_ + ow * stride_ + j;
                            sum += in[at];
                            if (in[at] > best) { best = in[at]; where = at; }
                        }
                    }
                    const std::size_t out_at = plane * oh_ * ow_ + oh * ow_ + ow;
                    y[out_at] = max_ ? best : sum * inv;
                    if (max_) arg_[out_at] = where;
                }
            }
        }
    }
    void backward(const double*, const double*, const double* dy, double* dx, const double* const*,
                  double* const*, const LayerContext&) override {
        if (!dx) return;
        std::fill(dx, dx + batch_ * c_ * h_ * w_, 0.0);
        const double inv = 1.0 / static_cast<double>(k_ * k_);
        for (std::size_t plane = 0; plane < batch_ * c_; ++plane) {
            double* out = dx + plane * h_ * w_;
            for (std::size_t oh = 0; oh < oh_; ++oh) {
                for (std::size_t ow = 0; ow < ow_; ++ow) {
                    const std::size_t at = plane * oh_ * ow_ + oh * ow_ + ow;
                    if (max_) {
                        out[arg_[at]] += dy[at];
                    } else {
                        for (std::size_t i = 0; i < k_; ++i) {
                            for (std::size_t j = 0; j < k_; ++j) out[(oh * stride_ + i) * w_ + ow * stride_ + j] += dy[at] * inv;
                        }
                    }
                }
            }
        }
    }

private:
    std::size_t batch_, c_, h_, w_, k_, stride_, oh_ = 0, ow_ = 0;
    bool max_;
    std::vector<std::size_t> arg_;
};

class SeqPoolLayer final : public Layer {
public:
    SeqPoolLayer(const LayerSpec& spec, std::size_t batch)
        : batch_(batch), t_(spec.geo[0]), d_(spec.geo[1]), mode_(spec.geo[2]) {}
    void forward(const double* x, double* y, const double* const*, const LayerContext&) override {
        for (std::size_t b = 0; b < batch_; ++b) {
            for (std::size_t d = 0; d < d_; ++d) {
                double v = 0.0;
                if (mode_ == 0) {
                    for (std::size_t t = 0; t < t_; ++t) v += x[(b * t_ + t) * d_ + d];
                    v /= static_cast<double>(t_);
                } else {
                    v = x[(b * t_ + (mode_ == 1 ? 0 : t_ - 1)) * d_ + d];
                }
                y[b * d_ + d] = v;
            }
        }
    }
    void backward(const double*, const double*, const double* dy, double* dx, const double* const*,
                  double* const*, const LayerContext&) override {
        if (!dx) return;
        std::fill(dx, dx + batch_ * t_ * d_, 0.0);
        for (std::size_t b = 0; b < batch_; ++b) {
            for (std::size_t d = 0; d < d_; ++d) {
                const double up = dy[b * d_ + d];
                if (mode_ == 0) {
                    for (std::size_t t = 0; t < t_; ++t) dx[(b * t_ + t) * d_ + d] = up / static_cast<double>(t_);
                } else {
                    dx[(b * t_ + (mode_ == 1 ? 0 : t_ - 1)) * d_ + d] = up;
                }
            }
        }
    }

private:
    std::size_t batch_, t_, d_, mode_;
};

class AttentionLayer final : public Layer {
public:
    AttentionLayer(const LayerSpec& spec, std::size_t batch)
        : batch_(batch), t_(spec.geo[0]), d_(spec.geo[1]), heads_(spec.geo[2]), causal_(spec.geo[3] != 0) {
        dh_ = d_ / heads_;
        const std::size_t n = batch_ * t_ * d_;
        for (std::vector<double>* v : {&q_, &k_, &v_, &ctx_, &dctx_, &dq_, &dk_, &dv_}) v->assign(n, 0.0);
        probs_.assign(batch_ * heads_ * t_ * t_, 0.0);
    }
    std::size_t scratch_doubles() const override { return 8 * batch_ * t_ * d_ + probs_.size(); }
    void forward(const double* x, double* y, const double* const* p, const LayerContext& ctx) override {
        const std::size_t rows = batch_ * t_;
        project(x, p[0], p[1], q_.data(), rows, ctx.threads);
        project(x, p[2], p[3], k_.data(), rows, ctx.threads);
        project(x, p[4], p[5], v_.data(), rows, ctx.threads);
        const double scale = 1.0 / std::sqrt(static_cast<double>(dh_));
        run_tasks(batch_ * heads_, ctx.threads, [&](std::size_t task) {
            const std::size_t b = task / heads_, h = task % heads_;
            for (std::size_t i = 0; i < t_; ++i) {
                const double* q = q_.data() + (b * t_ + i) * d_ + h * dh_;
                double* prob = probs_.data() + ((b * heads_ + h) * t_ + i) * t_;
                const std::size_t limit = causal_ ? i + 1 : t_;
                double top = -std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < limit; ++j) {
                    const double* key = k_.data() + (b * t_ + j) * d_ + h * dh_;
                    double s = 0.0;
                    for (std::size_t e = 0; e < dh_; ++e) s += q[e] * key[e];
                    prob[j] = s * scale;
                    top = std::max(top, prob[j]);
                }
                double sum = 0.0;
                for (std::size_t j = 0; j < limit; ++j) {
                    prob[j] = std::exp(prob[j] - top);
                    sum += prob[j];
                }
                for (std::size_t j = 0; j < limit; ++j) prob[j] /= sum;
                for (std::size_t j = limit; j < t_; ++j) prob[j] = 0.0;
                double* context = ctx_.data() + (b * t_ + i) * d_ + h * dh_;
                std::fill(context, context + dh_, 0.0);
                for (std::size_t j = 0; j < limit; ++j) {
                    const double* value = v_.data() + (b * t_ + j) * d_ + h * dh_;
                    for (std::size_t e = 0; e < dh_; ++e) context[e] += prob[j] * value[e];
                }
            }
        });
        project(ctx_.data(), p[6], p[7], y, rows, ctx.threads);
    }
    void backward(const double* x, const double*, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext& ctx) override {
        const std::size_t rows = batch_ * t_;
        weight_grad(ctx_.data(), dy, g[6], g[7], rows, ctx.threads);
        aik::gemm(rows, d_, d_, dy, static_cast<std::ptrdiff_t>(d_), 1, p[6], 1, static_cast<std::ptrdiff_t>(d_),
                  dctx_.data(), static_cast<std::ptrdiff_t>(d_), false, ctx.threads);
        for (std::vector<double>* v : {&dq_, &dk_, &dv_}) std::fill(v->begin(), v->end(), 0.0);
        const double scale = 1.0 / std::sqrt(static_cast<double>(dh_));
        run_tasks(batch_ * heads_, ctx.threads, [&](std::size_t task) {
            const std::size_t b = task / heads_, h = task % heads_;
            std::vector<double> dp(t_);
            for (std::size_t i = 0; i < t_; ++i) {
                const double* prob = probs_.data() + ((b * heads_ + h) * t_ + i) * t_;
                const double* dc = dctx_.data() + (b * t_ + i) * d_ + h * dh_;
                const double* q = q_.data() + (b * t_ + i) * d_ + h * dh_;
                double* dq = dq_.data() + (b * t_ + i) * d_ + h * dh_;
                const std::size_t limit = causal_ ? i + 1 : t_;
                double weighted = 0.0;
                for (std::size_t j = 0; j < limit; ++j) {
                    const double* value = v_.data() + (b * t_ + j) * d_ + h * dh_;
                    double* dvalue = dv_.data() + (b * t_ + j) * d_ + h * dh_;
                    double s = 0.0;
                    for (std::size_t e = 0; e < dh_; ++e) {
                        s += dc[e] * value[e];
                        dvalue[e] += prob[j] * dc[e];
                    }
                    dp[j] = s;
                    weighted += prob[j] * s;
                }
                for (std::size_t j = 0; j < limit; ++j) {
                    const double ds = prob[j] * (dp[j] - weighted) * scale;
                    const double* key = k_.data() + (b * t_ + j) * d_ + h * dh_;
                    double* dkey = dk_.data() + (b * t_ + j) * d_ + h * dh_;
                    for (std::size_t e = 0; e < dh_; ++e) {
                        dq[e] += ds * key[e];
                        dkey[e] += ds * q[e];
                    }
                }
            }
        });
        weight_grad(x, dq_.data(), g[0], g[1], rows, ctx.threads);
        weight_grad(x, dk_.data(), g[2], g[3], rows, ctx.threads);
        weight_grad(x, dv_.data(), g[4], g[5], rows, ctx.threads);
        if (!dx) return;
        const double* ups[3] = {dq_.data(), dk_.data(), dv_.data()};
        const double* weights[3] = {p[0], p[2], p[4]};
        for (int i = 0; i < 3; ++i) {
            aik::gemm(rows, d_, d_, ups[i], static_cast<std::ptrdiff_t>(d_), 1, weights[i], 1, static_cast<std::ptrdiff_t>(d_),
                      dx, static_cast<std::ptrdiff_t>(d_), i != 0, ctx.threads);
        }
    }

private:
    void project(const double* in, const double* weight, const double* bias, double* out, std::size_t rows, unsigned threads) {
        aik::gemm(rows, d_, d_, in, static_cast<std::ptrdiff_t>(d_), 1, weight, static_cast<std::ptrdiff_t>(d_), 1, out,
                  static_cast<std::ptrdiff_t>(d_), false, threads);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t j = 0; j < d_; ++j) out[r * d_ + j] += bias[j];
        }
    }
    void weight_grad(const double* in, const double* up, double* gw, double* gb, std::size_t rows, unsigned threads) {
        aik::gemm(d_, d_, rows, in, 1, static_cast<std::ptrdiff_t>(d_), up, static_cast<std::ptrdiff_t>(d_), 1, gw,
                  static_cast<std::ptrdiff_t>(d_), false, threads);
        std::fill(gb, gb + d_, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t j = 0; j < d_; ++j) gb[j] += up[r * d_ + j];
        }
    }

    std::size_t batch_, t_, d_, heads_, dh_ = 0;
    bool causal_;
    std::vector<double> q_, k_, v_, ctx_, dctx_, dq_, dk_, dv_, probs_;
};

class CrossAttentionLayer final : public Layer {
public:
    CrossAttentionLayer(const LayerSpec& spec, std::size_t batch)
        : batch_(batch), tq_(spec.geo[0]), d_(spec.geo[1]), heads_(spec.geo[2]), tk_(spec.geo[3]), dc_(spec.geo[4]),
          offset_(spec.geo[6]), width_(spec.geo[7]) {
        dh_ = d_ / heads_;
        const std::size_t nq = batch_ * tq_ * d_, nk = batch_ * tk_ * d_;
        for (std::vector<double>* v : {&q_, &ctx_, &dctx_, &dq_}) v->assign(nq, 0.0);
        for (std::vector<double>* v : {&k_, &v_, &dk_, &dv_}) v->assign(nk, 0.0);
        cin_.assign(batch_ * tk_ * dc_, 0.0);
        dcin_.assign(batch_ * tk_ * dc_, 0.0);
        probs_.assign(batch_ * heads_ * tq_ * tk_, 0.0);
    }
    std::size_t scratch_doubles() const override {
        return 4 * batch_ * tq_ * d_ + 4 * batch_ * tk_ * d_ + 2 * cin_.size() + probs_.size();
    }
    bool takes_context() const override { return true; }
    void forward(const double*, double*, const double* const*, const LayerContext&) override {
        throw std::runtime_error("ai::compile cross_attention needs a context stream");
    }
    void backward(const double*, const double*, const double*, double*, const double* const*, double* const*,
                  const LayerContext&) override {
        throw std::runtime_error("ai::compile cross_attention needs a context stream");
    }
    void forward_context(const double* x, const double* context, double* y, const double* const* p,
                         const LayerContext& ctx) override {
        gather_context(context);
        const std::size_t rows_q = batch_ * tq_, rows_k = batch_ * tk_;
        project(x, d_, p[0], p[1], q_.data(), rows_q, ctx.threads);
        project(cin_.data(), dc_, p[2], p[3], k_.data(), rows_k, ctx.threads);
        project(cin_.data(), dc_, p[4], p[5], v_.data(), rows_k, ctx.threads);
        const double scale = 1.0 / std::sqrt(static_cast<double>(dh_));
        run_tasks(batch_ * heads_, ctx.threads, [&](std::size_t task) {
            const std::size_t b = task / heads_, h = task % heads_;
            for (std::size_t i = 0; i < tq_; ++i) {
                const double* q = q_.data() + (b * tq_ + i) * d_ + h * dh_;
                double* prob = probs_.data() + ((b * heads_ + h) * tq_ + i) * tk_;
                double top = -std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < tk_; ++j) {
                    const double* key = k_.data() + (b * tk_ + j) * d_ + h * dh_;
                    double s = 0.0;
                    for (std::size_t e = 0; e < dh_; ++e) s += q[e] * key[e];
                    prob[j] = s * scale;
                    top = std::max(top, prob[j]);
                }
                double sum = 0.0;
                for (std::size_t j = 0; j < tk_; ++j) {
                    prob[j] = std::exp(prob[j] - top);
                    sum += prob[j];
                }
                for (std::size_t j = 0; j < tk_; ++j) prob[j] /= sum;
                double* context_row = ctx_.data() + (b * tq_ + i) * d_ + h * dh_;
                std::fill(context_row, context_row + dh_, 0.0);
                for (std::size_t j = 0; j < tk_; ++j) {
                    const double* value = v_.data() + (b * tk_ + j) * d_ + h * dh_;
                    for (std::size_t e = 0; e < dh_; ++e) context_row[e] += prob[j] * value[e];
                }
            }
        });
        project(ctx_.data(), d_, p[6], p[7], y, rows_q, ctx.threads);
    }
    void backward_context(const double* x, const double*, const double*, const double* dy, double* dx,
                          double* dcontext, const double* const* p, double* const* g,
                          const LayerContext& ctx) override {
        const std::size_t rows_q = batch_ * tq_, rows_k = batch_ * tk_;
        weight_grad(ctx_.data(), d_, dy, g[6], g[7], rows_q, ctx.threads);
        aik::gemm(rows_q, d_, d_, dy, static_cast<std::ptrdiff_t>(d_), 1, p[6], 1, static_cast<std::ptrdiff_t>(d_),
                  dctx_.data(), static_cast<std::ptrdiff_t>(d_), false, ctx.threads);
        for (std::vector<double>* v : {&dq_, &dk_, &dv_}) std::fill(v->begin(), v->end(), 0.0);
        const double scale = 1.0 / std::sqrt(static_cast<double>(dh_));
        run_tasks(batch_ * heads_, ctx.threads, [&](std::size_t task) {
            const std::size_t b = task / heads_, h = task % heads_;
            std::vector<double> dp(tk_);
            for (std::size_t i = 0; i < tq_; ++i) {
                const double* prob = probs_.data() + ((b * heads_ + h) * tq_ + i) * tk_;
                const double* dc = dctx_.data() + (b * tq_ + i) * d_ + h * dh_;
                const double* q = q_.data() + (b * tq_ + i) * d_ + h * dh_;
                double* dq = dq_.data() + (b * tq_ + i) * d_ + h * dh_;
                double weighted = 0.0;
                for (std::size_t j = 0; j < tk_; ++j) {
                    const double* value = v_.data() + (b * tk_ + j) * d_ + h * dh_;
                    double* dvalue = dv_.data() + (b * tk_ + j) * d_ + h * dh_;
                    double s = 0.0;
                    for (std::size_t e = 0; e < dh_; ++e) {
                        s += dc[e] * value[e];
                        dvalue[e] += prob[j] * dc[e];
                    }
                    dp[j] = s;
                    weighted += prob[j] * s;
                }
                for (std::size_t j = 0; j < tk_; ++j) {
                    const double ds = prob[j] * (dp[j] - weighted) * scale;
                    const double* key = k_.data() + (b * tk_ + j) * d_ + h * dh_;
                    double* dkey = dk_.data() + (b * tk_ + j) * d_ + h * dh_;
                    for (std::size_t e = 0; e < dh_; ++e) {
                        dq[e] += ds * key[e];
                        dkey[e] += ds * q[e];
                    }
                }
            }
        });
        weight_grad(x, d_, dq_.data(), g[0], g[1], rows_q, ctx.threads);
        weight_grad(cin_.data(), dc_, dk_.data(), g[2], g[3], rows_k, ctx.threads);
        weight_grad(cin_.data(), dc_, dv_.data(), g[4], g[5], rows_k, ctx.threads);
        if (dx) {
            aik::gemm(rows_q, d_, d_, dq_.data(), static_cast<std::ptrdiff_t>(d_), 1, p[0], 1,
                      static_cast<std::ptrdiff_t>(d_), dx, static_cast<std::ptrdiff_t>(d_), false, ctx.threads);
        }
        if (!dcontext) return;
        aik::gemm(rows_k, dc_, d_, dk_.data(), static_cast<std::ptrdiff_t>(d_), 1, p[2], 1, static_cast<std::ptrdiff_t>(d_),
                  dcin_.data(), static_cast<std::ptrdiff_t>(dc_), false, ctx.threads);
        aik::gemm(rows_k, dc_, d_, dv_.data(), static_cast<std::ptrdiff_t>(d_), 1, p[4], 1, static_cast<std::ptrdiff_t>(d_),
                  dcin_.data(), static_cast<std::ptrdiff_t>(dc_), true, ctx.threads);
        const std::size_t used = tk_ * dc_;
        for (std::size_t b = 0; b < batch_; ++b) {
            double* row = dcontext + b * width_;
            std::fill(row, row + width_, 0.0);
            std::copy(dcin_.begin() + static_cast<std::ptrdiff_t>(b * used),
                      dcin_.begin() + static_cast<std::ptrdiff_t>((b + 1) * used), row + offset_);
        }
    }

private:
    void gather_context(const double* context) {
        const std::size_t used = tk_ * dc_;
        for (std::size_t b = 0; b < batch_; ++b) {
            const double* row = context + b * width_ + offset_;
            std::copy(row, row + used, cin_.begin() + static_cast<std::ptrdiff_t>(b * used));
        }
    }
    void project(const double* in, std::size_t in_dim, const double* weight, const double* bias, double* out,
                 std::size_t rows, unsigned threads) {
        aik::gemm(rows, d_, in_dim, in, static_cast<std::ptrdiff_t>(in_dim), 1, weight, static_cast<std::ptrdiff_t>(d_), 1,
                  out, static_cast<std::ptrdiff_t>(d_), false, threads);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t j = 0; j < d_; ++j) out[r * d_ + j] += bias[j];
        }
    }
    void weight_grad(const double* in, std::size_t in_dim, const double* up, double* gw, double* gb, std::size_t rows,
                     unsigned threads) {
        aik::gemm(in_dim, d_, rows, in, 1, static_cast<std::ptrdiff_t>(in_dim), up, static_cast<std::ptrdiff_t>(d_), 1, gw,
                  static_cast<std::ptrdiff_t>(d_), false, threads);
        std::fill(gb, gb + d_, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t j = 0; j < d_; ++j) gb[j] += up[r * d_ + j];
        }
    }

    std::size_t batch_, tq_, d_, heads_, tk_, dc_, offset_, width_, dh_ = 0;
    std::vector<double> q_, k_, v_, ctx_, dctx_, dq_, dk_, dv_, cin_, dcin_, probs_;
};

}

const char* kernel_name(KernelKind kind) {
    switch (kind) {
        case KernelKind::Activation: return "activation";
        case KernelKind::TokenLinear: return "linear";
        case KernelKind::LayerNorm: return "layer_norm";
        case KernelKind::RmsNorm: return "rms_norm";
        case KernelKind::BatchNorm: return "batch_norm";
        case KernelKind::Dropout: return "dropout";
        case KernelKind::Embedding: return "embedding";
        case KernelKind::PosEncode: return "positional_encoding";
        case KernelKind::Conv2d: return "conv2d";
        case KernelKind::MaxPool2d: return "max_pool2d";
        case KernelKind::AvgPool2d: return "avg_pool2d";
        case KernelKind::SeqPool: return "sequence_pool";
        case KernelKind::Attention: return "attention";
        case KernelKind::CausalAttention: return "causal_attention";
        case KernelKind::SwiGlu: return "swiglu";
        case KernelKind::Conv3d: return "conv3d";
        case KernelKind::Fusion: return "fusion";
        case KernelKind::Permute: return "permute";
        case KernelKind::PosLearned: return "learned_positions";
        case KernelKind::CrossAttention: return "cross_attention";
    }
    return "unknown";
}

const char* nl_name(Nl nl) {
    switch (nl) {
        case Nl::Linear: return "linear";
        case Nl::Relu: return "relu";
        case Nl::Sigmoid: return "sigmoid";
        case Nl::Tanh: return "tanh";
        case Nl::Gelu: return "gelu";
        case Nl::Silu: return "silu";
        case Nl::LeakyRelu: return "leaky_relu";
    }
    return "linear";
}

bool parse_nl(const std::string& name, Nl& out) {
    for (Nl candidate : {Nl::Linear, Nl::Relu, Nl::Sigmoid, Nl::Tanh, Nl::Gelu, Nl::Silu, Nl::LeakyRelu}) {
        if (name == nl_name(candidate)) {
            out = candidate;
            return true;
        }
    }
    return false;
}

std::unique_ptr<Layer> make_layer(const LayerSpec& spec, std::size_t batch) {
    switch (spec.op) {
        case KernelKind::Activation: {
            auto layer = std::unique_ptr<ActivationLayer>(new ActivationLayer(spec.nl));
            layer->count_ = batch * spec.in;
            return layer;
        }
        case KernelKind::TokenLinear: return std::unique_ptr<Layer>(new TokenLinearLayer(spec, batch));
        case KernelKind::LayerNorm: return std::unique_ptr<Layer>(new LayerNormLayer(spec, batch, false));
        case KernelKind::RmsNorm: return std::unique_ptr<Layer>(new LayerNormLayer(spec, batch, true));
        case KernelKind::BatchNorm: {
            if (batch * spec.geo[1] < 2) {
                throw std::runtime_error("ai::compile batch_norm needs at least 2 values per channel; use a larger batch or layer_norm");
            }
            return std::unique_ptr<Layer>(new BatchNormLayer(spec, batch));
        }
        case KernelKind::Dropout: return std::unique_ptr<Layer>(new DropoutLayer(spec, batch * spec.in));
        case KernelKind::Embedding: return std::unique_ptr<Layer>(new EmbeddingLayer(spec, batch));
        case KernelKind::PosEncode: return std::unique_ptr<Layer>(new PosEncodeLayer(spec, batch));
        case KernelKind::Conv2d: return std::unique_ptr<Layer>(new ConvLayer(spec, batch));
        case KernelKind::MaxPool2d: return std::unique_ptr<Layer>(new PoolLayer(spec, batch, true));
        case KernelKind::AvgPool2d: return std::unique_ptr<Layer>(new PoolLayer(spec, batch, false));
        case KernelKind::SeqPool: return std::unique_ptr<Layer>(new SeqPoolLayer(spec, batch));
        case KernelKind::Attention: return std::unique_ptr<Layer>(new AttentionLayer(spec, batch));
        case KernelKind::CausalAttention: return make_causal_attention_layer(spec, batch);
        case KernelKind::SwiGlu: return make_swiglu_layer(spec, batch);
        case KernelKind::Conv3d: return std::unique_ptr<Layer>(new Conv3dLayer(spec, batch));
        case KernelKind::Fusion: return make_fusion_layer(spec, batch);
        case KernelKind::Permute: return std::unique_ptr<Layer>(new PermuteLayer(spec, batch));
        case KernelKind::PosLearned: return std::unique_ptr<Layer>(new PosLearnedLayer(spec, batch));
        case KernelKind::CrossAttention: return std::unique_ptr<Layer>(new CrossAttentionLayer(spec, batch));
    }
    throw std::runtime_error("ai::compile does not know this layer kind");
}

}
}
