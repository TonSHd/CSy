#include "ai_layers.hpp"

#include "ai_gemm.hpp"
#include "ai_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace csy {
namespace aig {
namespace {

constexpr std::size_t kRowTasks = 64;
constexpr std::size_t kNormChunks = 8;

template <class F>
void run_tasks(std::size_t tasks, unsigned threads, F&& body) {
    if (tasks <= 1 || threads <= 1) {
        for (std::size_t t = 0; t < tasks; ++t) body(t);
        return;
    }
    aik::parallel_for(tasks, static_cast<unsigned>(std::min<std::size_t>(threads, tasks)), body);
}

double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

struct Range {
    std::size_t begin;
    std::size_t end;
};

Range split(std::size_t task, std::size_t tasks, std::size_t total) {
    return Range{task * total / tasks, (task + 1) * total / tasks};
}

class CausalAttentionLayer final : public Layer {
public:
    CausalAttentionLayer(const LayerSpec& spec, std::size_t batch)
        : batch_(batch), t_(spec.geo[0]), d_(spec.geo[1]), heads_(spec.geo[2]), kv_(spec.geo[3]), hd_(spec.geo[4]),
          rd_(spec.geo[5]), prefix_(spec.geo.size() > 6 ? spec.geo[6] : 0), theta_(spec.real[0]), eps_(spec.real[1]) {
        half_ = rd_ / 2;
        group_ = heads_ / kv_;
        rows_ = batch_ * t_;
        adim_ = heads_ * hd_;
        qdim_ = adim_ * 2;
        kvdim_ = kv_ * hd_;
        cos_.assign(t_ * half_, 0.0);
        sin_.assign(t_ * half_, 0.0);
        for (std::size_t pos = 0; pos < t_; ++pos) {
            for (std::size_t i = 0; i < half_; ++i) {
                const double freq = std::pow(theta_, -2.0 * static_cast<double>(i) / static_cast<double>(rd_));
                const double angle = static_cast<double>(pos) * freq;
                cos_[pos * half_ + i] = std::cos(angle);
                sin_[pos * half_ + i] = std::sin(angle);
            }
        }
        qg_.assign(rows_ * qdim_, 0.0);
        kraw_.assign(rows_ * kvdim_, 0.0);
        v_.assign(rows_ * kvdim_, 0.0);
        qrot_.assign(rows_ * adim_, 0.0);
        krot_.assign(rows_ * kvdim_, 0.0);
        qinv_.assign(rows_ * heads_, 0.0);
        kinv_.assign(rows_ * kv_, 0.0);
        probs_.assign(batch_ * heads_ * t_ * t_, 0.0);
        octx_.assign(rows_ * adim_, 0.0);
        gated_.assign(rows_ * adim_, 0.0);
        dgated_.assign(rows_ * adim_, 0.0);
        doctx_.assign(rows_ * adim_, 0.0);
        dqg_.assign(rows_ * qdim_, 0.0);
        dqrot_.assign(rows_ * adim_, 0.0);
        dkrot_.assign(rows_ * kvdim_, 0.0);
        dkraw_.assign(rows_ * kvdim_, 0.0);
        dvv_.assign(rows_ * kvdim_, 0.0);
        dqw_part_.assign(kNormChunks * hd_, 0.0);
        dkw_part_.assign(kNormChunks * hd_, 0.0);
    }

    std::size_t scratch_doubles() const override {
        return qg_.size() + kraw_.size() + v_.size() + qrot_.size() + krot_.size() + qinv_.size() + kinv_.size() +
               probs_.size() + octx_.size() + gated_.size() + dgated_.size() + doctx_.size() + dqg_.size() +
               dqrot_.size() + dkrot_.size() + dkraw_.size() + dvv_.size() + dqw_part_.size() + dkw_part_.size();
    }

    void forward(const double* x, double* y, const double* const* p, const LayerContext& ctx) override {
        const unsigned threads = ctx.threads;
        project(x, p[0], qdim_, qg_.data(), threads);
        project(x, p[1], kvdim_, kraw_.data(), threads);
        project(x, p[2], kvdim_, v_.data(), threads);
        const double* qw = p[4];
        const double* kw = p[5];
        const std::size_t tasks = std::min(rows_, kRowTasks);
        run_tasks(tasks, threads, [&](std::size_t task) {
            const Range range = split(task, tasks, rows_);
            for (std::size_t r = range.begin; r < range.end; ++r) prepare_row(r, qw, kw);
        });
        const double scale = 1.0 / std::sqrt(static_cast<double>(hd_));
        run_tasks(batch_ * heads_, threads, [&](std::size_t task) {
            const std::size_t b = task / heads_;
            const std::size_t h = task % heads_;
            const std::size_t kvh = h / group_;
            for (std::size_t i = 0; i < t_; ++i) {
                const std::size_t r = b * t_ + i;
                const std::size_t lim = i < prefix_ ? prefix_ : i + 1;
                const double* q = qrot_.data() + r * adim_ + h * hd_;
                double* prob = probs_.data() + ((b * heads_ + h) * t_ + i) * t_;
                double top = -std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < lim; ++j) {
                    const double* key = krot_.data() + (b * t_ + j) * kvdim_ + kvh * hd_;
                    double s = 0.0;
                    for (std::size_t e = 0; e < hd_; ++e) s += q[e] * key[e];
                    prob[j] = s * scale;
                    top = std::max(top, prob[j]);
                }
                double sum = 0.0;
                for (std::size_t j = 0; j < lim; ++j) {
                    prob[j] = std::exp(prob[j] - top);
                    sum += prob[j];
                }
                for (std::size_t j = 0; j < lim; ++j) prob[j] /= sum;
                for (std::size_t j = lim; j < t_; ++j) prob[j] = 0.0;
                double* o = octx_.data() + r * adim_ + h * hd_;
                std::fill(o, o + hd_, 0.0);
                for (std::size_t j = 0; j < lim; ++j) {
                    const double* value = v_.data() + (b * t_ + j) * kvdim_ + kvh * hd_;
                    for (std::size_t e = 0; e < hd_; ++e) o[e] += prob[j] * value[e];
                }
                const double* gate = qg_.data() + r * qdim_ + h * 2 * hd_ + hd_;
                double* out = gated_.data() + r * adim_ + h * hd_;
                for (std::size_t e = 0; e < hd_; ++e) out[e] = o[e] * sigmoid(gate[e]);
            }
        });
        aik::gemm(rows_, d_, adim_, gated_.data(), static_cast<std::ptrdiff_t>(adim_), 1, p[3],
                  static_cast<std::ptrdiff_t>(d_), 1, y, static_cast<std::ptrdiff_t>(d_), false, threads);
    }

    void backward(const double* x, const double*, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext& ctx) override {
        const unsigned threads = ctx.threads;
        aik::gemm(adim_, d_, rows_, gated_.data(), 1, static_cast<std::ptrdiff_t>(adim_), dy,
                  static_cast<std::ptrdiff_t>(d_), 1, g[3], static_cast<std::ptrdiff_t>(d_), false, threads);
        aik::gemm(rows_, adim_, d_, dy, static_cast<std::ptrdiff_t>(d_), 1, p[3], 1, static_cast<std::ptrdiff_t>(d_),
                  dgated_.data(), static_cast<std::ptrdiff_t>(adim_), false, threads);
        std::fill(dqrot_.begin(), dqrot_.end(), 0.0);
        std::fill(dkrot_.begin(), dkrot_.end(), 0.0);
        std::fill(dvv_.begin(), dvv_.end(), 0.0);
        const std::size_t tasks = std::min(rows_, kRowTasks);
        run_tasks(tasks, threads, [&](std::size_t task) {
            const Range range = split(task, tasks, rows_);
            for (std::size_t r = range.begin; r < range.end; ++r) {
                for (std::size_t h = 0; h < heads_; ++h) {
                    const double* gate = qg_.data() + r * qdim_ + h * 2 * hd_ + hd_;
                    double* dgate = dqg_.data() + r * qdim_ + h * 2 * hd_ + hd_;
                    const double* o = octx_.data() + r * adim_ + h * hd_;
                    const double* up = dgated_.data() + r * adim_ + h * hd_;
                    double* dc = doctx_.data() + r * adim_ + h * hd_;
                    for (std::size_t e = 0; e < hd_; ++e) {
                        const double sg = sigmoid(gate[e]);
                        dgate[e] = up[e] * o[e] * sg * (1.0 - sg);
                        dc[e] = up[e] * sg;
                    }
                }
            }
        });
        const double scale = 1.0 / std::sqrt(static_cast<double>(hd_));
        run_tasks(batch_ * kv_, threads, [&](std::size_t task) {
            const std::size_t b = task / kv_;
            const std::size_t kvh = task % kv_;
            std::vector<double> dp(t_);
            for (std::size_t member = 0; member < group_; ++member) {
                const std::size_t h = kvh * group_ + member;
                for (std::size_t i = 0; i < t_; ++i) {
                    const std::size_t r = b * t_ + i;
                    const std::size_t lim = i < prefix_ ? prefix_ : i + 1;
                    const double* prob = probs_.data() + ((b * heads_ + h) * t_ + i) * t_;
                    const double* dc = doctx_.data() + r * adim_ + h * hd_;
                    const double* q = qrot_.data() + r * adim_ + h * hd_;
                    double* dq = dqrot_.data() + r * adim_ + h * hd_;
                    double weighted = 0.0;
                    for (std::size_t j = 0; j < lim; ++j) {
                        const std::size_t offset = (b * t_ + j) * kvdim_ + kvh * hd_;
                        const double* value = v_.data() + offset;
                        double* dvalue = dvv_.data() + offset;
                        double s = 0.0;
                        for (std::size_t e = 0; e < hd_; ++e) {
                            s += dc[e] * value[e];
                            dvalue[e] += prob[j] * dc[e];
                        }
                        dp[j] = s;
                        weighted += prob[j] * s;
                    }
                    for (std::size_t j = 0; j < lim; ++j) {
                        const double ds = prob[j] * (dp[j] - weighted) * scale;
                        const std::size_t offset = (b * t_ + j) * kvdim_ + kvh * hd_;
                        const double* key = krot_.data() + offset;
                        double* dkey = dkrot_.data() + offset;
                        for (std::size_t e = 0; e < hd_; ++e) {
                            dq[e] += ds * key[e];
                            dkey[e] += ds * q[e];
                        }
                    }
                }
            }
        });
        const double* qw = p[4];
        const double* kw = p[5];
        run_tasks(kNormChunks, threads, [&](std::size_t chunk) {
            double* dqw = dqw_part_.data() + chunk * hd_;
            double* dkw = dkw_part_.data() + chunk * hd_;
            std::fill(dqw, dqw + hd_, 0.0);
            std::fill(dkw, dkw + hd_, 0.0);
            const Range range = split(chunk, kNormChunks, rows_);
            for (std::size_t r = range.begin; r < range.end; ++r) {
                const std::size_t pos = r % t_;
                const double* c = cos_.data() + pos * half_;
                const double* s = sin_.data() + pos * half_;
                for (std::size_t h = 0; h < heads_; ++h) {
                    double* up = dqrot_.data() + r * adim_ + h * hd_;
                    unrotate(up, c, s);
                    norm_backward(up, qg_.data() + r * qdim_ + h * 2 * hd_, qinv_[r * heads_ + h], qw,
                                  dqg_.data() + r * qdim_ + h * 2 * hd_, dqw);
                }
                for (std::size_t h = 0; h < kv_; ++h) {
                    double* up = dkrot_.data() + r * kvdim_ + h * hd_;
                    unrotate(up, c, s);
                    norm_backward(up, kraw_.data() + r * kvdim_ + h * hd_, kinv_[r * kv_ + h], kw,
                                  dkraw_.data() + r * kvdim_ + h * hd_, dkw);
                }
            }
        });
        for (std::size_t e = 0; e < hd_; ++e) {
            double qsum = 0.0, ksum = 0.0;
            for (std::size_t chunk = 0; chunk < kNormChunks; ++chunk) {
                qsum += dqw_part_[chunk * hd_ + e];
                ksum += dkw_part_[chunk * hd_ + e];
            }
            g[4][e] = qsum;
            g[5][e] = ksum;
        }
        weight_grad(x, dqg_.data(), qdim_, g[0], threads);
        weight_grad(x, dkraw_.data(), kvdim_, g[1], threads);
        weight_grad(x, dvv_.data(), kvdim_, g[2], threads);
        if (!dx) return;
        aik::gemm(rows_, d_, qdim_, dqg_.data(), static_cast<std::ptrdiff_t>(qdim_), 1, p[0], 1,
                  static_cast<std::ptrdiff_t>(qdim_), dx, static_cast<std::ptrdiff_t>(d_), false, threads);
        aik::gemm(rows_, d_, kvdim_, dkraw_.data(), static_cast<std::ptrdiff_t>(kvdim_), 1, p[1], 1,
                  static_cast<std::ptrdiff_t>(kvdim_), dx, static_cast<std::ptrdiff_t>(d_), true, threads);
        aik::gemm(rows_, d_, kvdim_, dvv_.data(), static_cast<std::ptrdiff_t>(kvdim_), 1, p[2], 1,
                  static_cast<std::ptrdiff_t>(kvdim_), dx, static_cast<std::ptrdiff_t>(d_), true, threads);
    }

private:
    void project(const double* x, const double* weight, std::size_t width, double* out, unsigned threads) {
        aik::gemm(rows_, width, d_, x, static_cast<std::ptrdiff_t>(d_), 1, weight, static_cast<std::ptrdiff_t>(width), 1,
                  out, static_cast<std::ptrdiff_t>(width), false, threads);
    }

    void weight_grad(const double* x, const double* up, std::size_t width, double* out, unsigned threads) {
        aik::gemm(d_, width, rows_, x, 1, static_cast<std::ptrdiff_t>(d_), up, static_cast<std::ptrdiff_t>(width), 1,
                  out, static_cast<std::ptrdiff_t>(width), false, threads);
    }

    void rotate(double* v, const double* c, const double* s) const {
        for (std::size_t i = 0; i < half_; ++i) {
            const double x1 = v[i];
            const double x2 = v[i + half_];
            v[i] = x1 * c[i] - x2 * s[i];
            v[i + half_] = x2 * c[i] + x1 * s[i];
        }
    }

    void unrotate(double* v, const double* c, const double* s) const {
        for (std::size_t i = 0; i < half_; ++i) {
            const double d1 = v[i];
            const double d2 = v[i + half_];
            v[i] = d1 * c[i] + d2 * s[i];
            v[i + half_] = d2 * c[i] - d1 * s[i];
        }
    }

    void prepare_row(std::size_t r, const double* qw, const double* kw) {
        const std::size_t pos = r % t_;
        const double* c = cos_.data() + pos * half_;
        const double* s = sin_.data() + pos * half_;
        for (std::size_t h = 0; h < heads_; ++h) {
            const double* q = qg_.data() + r * qdim_ + h * 2 * hd_;
            double* out = qrot_.data() + r * adim_ + h * hd_;
            double ss = 0.0;
            for (std::size_t e = 0; e < hd_; ++e) ss += q[e] * q[e];
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(hd_) + eps_);
            qinv_[r * heads_ + h] = inv;
            for (std::size_t e = 0; e < hd_; ++e) out[e] = q[e] * inv * (1.0 + qw[e]);
            rotate(out, c, s);
        }
        for (std::size_t h = 0; h < kv_; ++h) {
            const double* k = kraw_.data() + r * kvdim_ + h * hd_;
            double* out = krot_.data() + r * kvdim_ + h * hd_;
            double ss = 0.0;
            for (std::size_t e = 0; e < hd_; ++e) ss += k[e] * k[e];
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(hd_) + eps_);
            kinv_[r * kv_ + h] = inv;
            for (std::size_t e = 0; e < hd_; ++e) out[e] = k[e] * inv * (1.0 + kw[e]);
            rotate(out, c, s);
        }
    }

    void norm_backward(const double* up, const double* raw, double inv, const double* weight, double* dx,
                       double* dweight) const {
        double dot = 0.0;
        for (std::size_t e = 0; e < hd_; ++e) {
            const double normalized = raw[e] * inv;
            dot += up[e] * (1.0 + weight[e]) * normalized;
            dweight[e] += up[e] * normalized;
        }
        dot /= static_cast<double>(hd_);
        for (std::size_t e = 0; e < hd_; ++e) {
            const double normalized = raw[e] * inv;
            dx[e] = inv * (up[e] * (1.0 + weight[e]) - normalized * dot);
        }
    }

    std::size_t batch_, t_, d_, heads_, kv_, hd_, rd_, prefix_;
    double theta_, eps_;
    std::size_t half_ = 0, group_ = 1, rows_ = 0, adim_ = 0, qdim_ = 0, kvdim_ = 0;
    std::vector<double> cos_, sin_;
    std::vector<double> qg_, kraw_, v_, qrot_, krot_, qinv_, kinv_, probs_, octx_, gated_;
    std::vector<double> dgated_, doctx_, dqg_, dqrot_, dkrot_, dkraw_, dvv_, dqw_part_, dkw_part_;
};

class SwiGluLayer final : public Layer {
public:
    SwiGluLayer(const LayerSpec& spec, std::size_t batch)
        : rows_(batch * spec.geo[0]), d_(spec.geo[1]), ff_(spec.geo[2]) {
        gate_.assign(rows_ * ff_, 0.0);
        up_.assign(rows_ * ff_, 0.0);
        act_.assign(rows_ * ff_, 0.0);
        dact_.assign(rows_ * ff_, 0.0);
        dgate_.assign(rows_ * ff_, 0.0);
        dup_.assign(rows_ * ff_, 0.0);
    }

    std::size_t scratch_doubles() const override {
        return gate_.size() + up_.size() + act_.size() + dact_.size() + dgate_.size() + dup_.size();
    }

    void forward(const double* x, double* y, const double* const* p, const LayerContext& ctx) override {
        const unsigned threads = ctx.threads;
        aik::gemm(rows_, ff_, d_, x, static_cast<std::ptrdiff_t>(d_), 1, p[0], static_cast<std::ptrdiff_t>(ff_), 1,
                  gate_.data(), static_cast<std::ptrdiff_t>(ff_), false, threads);
        aik::gemm(rows_, ff_, d_, x, static_cast<std::ptrdiff_t>(d_), 1, p[1], static_cast<std::ptrdiff_t>(ff_), 1,
                  up_.data(), static_cast<std::ptrdiff_t>(ff_), false, threads);
        const std::size_t count = rows_ * ff_;
        for (std::size_t i = 0; i < count; ++i) act_[i] = gate_[i] * sigmoid(gate_[i]) * up_[i];
        aik::gemm(rows_, d_, ff_, act_.data(), static_cast<std::ptrdiff_t>(ff_), 1, p[2], static_cast<std::ptrdiff_t>(d_),
                  1, y, static_cast<std::ptrdiff_t>(d_), false, threads);
    }

    void backward(const double* x, const double*, const double* dy, double* dx, const double* const* p,
                  double* const* g, const LayerContext& ctx) override {
        const unsigned threads = ctx.threads;
        aik::gemm(ff_, d_, rows_, act_.data(), 1, static_cast<std::ptrdiff_t>(ff_), dy, static_cast<std::ptrdiff_t>(d_),
                  1, g[2], static_cast<std::ptrdiff_t>(d_), false, threads);
        aik::gemm(rows_, ff_, d_, dy, static_cast<std::ptrdiff_t>(d_), 1, p[2], 1, static_cast<std::ptrdiff_t>(d_),
                  dact_.data(), static_cast<std::ptrdiff_t>(ff_), false, threads);
        const std::size_t count = rows_ * ff_;
        for (std::size_t i = 0; i < count; ++i) {
            const double z = gate_[i];
            const double s = sigmoid(z);
            const double silu = z * s;
            const double slope = s * (1.0 + z * (1.0 - s));
            dgate_[i] = dact_[i] * up_[i] * slope;
            dup_[i] = dact_[i] * silu;
        }
        aik::gemm(d_, ff_, rows_, x, 1, static_cast<std::ptrdiff_t>(d_), dgate_.data(), static_cast<std::ptrdiff_t>(ff_),
                  1, g[0], static_cast<std::ptrdiff_t>(ff_), false, threads);
        aik::gemm(d_, ff_, rows_, x, 1, static_cast<std::ptrdiff_t>(d_), dup_.data(), static_cast<std::ptrdiff_t>(ff_),
                  1, g[1], static_cast<std::ptrdiff_t>(ff_), false, threads);
        if (!dx) return;
        aik::gemm(rows_, d_, ff_, dgate_.data(), static_cast<std::ptrdiff_t>(ff_), 1, p[0], 1,
                  static_cast<std::ptrdiff_t>(ff_), dx, static_cast<std::ptrdiff_t>(d_), false, threads);
        aik::gemm(rows_, d_, ff_, dup_.data(), static_cast<std::ptrdiff_t>(ff_), 1, p[1], 1,
                  static_cast<std::ptrdiff_t>(ff_), dx, static_cast<std::ptrdiff_t>(d_), true, threads);
    }

private:
    std::size_t rows_, d_, ff_;
    std::vector<double> gate_, up_, act_, dact_, dgate_, dup_;
};

}

std::unique_ptr<Layer> make_causal_attention_layer(const LayerSpec& spec, std::size_t batch) {
    return std::unique_ptr<Layer>(new CausalAttentionLayer(spec, batch));
}

std::unique_ptr<Layer> make_swiglu_layer(const LayerSpec& spec, std::size_t batch) {
    return std::unique_ptr<Layer>(new SwiGluLayer(spec, batch));
}

}
}
